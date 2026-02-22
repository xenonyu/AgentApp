"""
混合检索模块：密集向量 + BM25 稀疏检索 + RRF 融合 + 可选 Voyage 重排序。

两阶段检索架构：
  Stage 1 - 广候选池（召回优先）
    1a. ChromaDB 密集向量检索（top-20）
    1b. BM25 稀疏检索（top-20）
    1c. RRF 融合 → 统一排序 top-20

  Stage 2 - 精排（精度优先，可选）
    2.  Voyage voyage-rerank-2 交叉编码器重排序 → top-5

为什么 RRF 优于分数归一化：
  BM25 分数依赖语料库 IDF 统计，余弦相似度在 [-1,1] 范围，
  两者量纲不同，归一化需要 per-corpus 校准且容易因分布漂移失效。
  RRF 只使用排名（rank），是跨系统的通用语言。

k=60 是 Cormack et al. 2009 论文中的标准值，
在大多数信息检索任务上都表现稳健。
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from rank_bm25 import BM25Okapi

from rag.vector_store import KnowledgeBaseVectorStore, get_vector_store

logger = logging.getLogger(__name__)

RRF_K = 60
DEFAULT_CANDIDATE_COUNT = 20
DEFAULT_FINAL_COUNT = 5


@dataclass
class RetrievalResult:
    """单条检索结果，包含文档内容、元数据、分数和检索方法。"""

    document: str
    metadata: dict
    score: float
    retrieval_method: str  # "dense" | "hybrid" | "reranked"


def _rrf_fuse(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion（互惠排名融合）。

    公式：score(d) = Σ_ranker 1 / (k + rank_i(d))

    Args:
        dense_results: 密集检索结果列表（含 "id" 字段）
        sparse_results: 稀疏检索结果列表（含 "id" 字段）
        k: RRF 常数，越大对排名差异越平滑，默认 60

    Returns:
        (doc_id, rrf_score) 列表，按分数降序排列
    """
    scores: dict[str, float] = {}

    for rank, result in enumerate(dense_results, start=1):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, result in enumerate(sparse_results, start=1):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """混合检索器：密集 + 稀疏 + RRF + 可选重排序。

    BM25 索引在初始化时从 ChromaDB 全量加载重建。
    对于演示规模（< 10k 文档），内存重建耗时 < 100ms。
    生产环境可序列化 BM25 索引到磁盘并增量更新。
    """

    def __init__(
        self,
        vector_store: Optional[KnowledgeBaseVectorStore] = None,
        voyage_api_key: Optional[str] = None,
    ) -> None:
        self._store = vector_store or get_vector_store()
        self._voyage_key = voyage_api_key or os.getenv("VOYAGE_API_KEY")
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: list[dict] = []
        self._rebuild_bm25_index()

    def _rebuild_bm25_index(self) -> None:
        """从 ChromaDB 全量加载并重建 BM25 内存索引。"""
        try:
            all_docs = self._store._collection.get(include=["documents", "metadatas"])
            if all_docs["documents"]:
                tokenized = [doc.lower().split() for doc in all_docs["documents"]]
                self._bm25 = BM25Okapi(tokenized)
                self._bm25_docs = [
                    {"id": id_, "document": doc, "metadata": meta}
                    for id_, doc, meta in zip(
                        all_docs["ids"],
                        all_docs["documents"],
                        all_docs["metadatas"],
                    )
                ]
                logger.info("BM25 index built: %d documents", len(self._bm25_docs))
            else:
                logger.info("BM25 index empty: no documents in knowledge base")
        except Exception as e:
            logger.warning("Failed to build BM25 index: %s", e)

    def refresh_bm25_index(self) -> None:
        """重新构建 BM25 索引（ingest 后调用以保持同步）。"""
        self._rebuild_bm25_index()

    def _sparse_search(
        self,
        query: str,
        n_results: int = DEFAULT_CANDIDATE_COUNT,
        filter_metadata: Optional[dict] = None,
    ) -> list[dict]:
        """BM25 稀疏检索，支持元数据过滤。

        BM25 在内存中运行，需手动应用与 ChromaDB 相同的 where 过滤条件，
        保证混合检索两个分支的过滤语义一致。
        """
        if self._bm25 is None or not self._bm25_docs:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(
            zip(scores, self._bm25_docs),
            key=lambda x: x[0],
            reverse=True,
        )
        results = []
        for _, doc in ranked:
            if filter_metadata:
                meta = doc.get("metadata", {})
                if not all(meta.get(k) == v for k, v in filter_metadata.items()):
                    continue
            results.append(doc)
            if len(results) >= n_results:
                break
        return results

    def _rerank_with_voyage(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = DEFAULT_FINAL_COUNT,
    ) -> list[dict]:
        """Voyage 交叉编码器重排序（两阶段第二阶段）。

        交叉编码器同时看到 query 和 document，比双编码器余弦相似度精度更高，
        但速度更慢。两阶段设计：bi-encoder 快速候选池 → cross-encoder 精排。
        无 API Key 时优雅降级，直接截取前 top_k 结果。
        """
        if not self._voyage_key or not candidates:
            return candidates[:top_k]

        try:
            import voyageai
            client = voyageai.Client(api_key=self._voyage_key)
            texts = [c["document"] for c in candidates]
            result = client.rerank(
                query=query,
                documents=texts,
                model="rerank-2",
                top_k=top_k,
            )
            reranked = []
            for item in result.results:
                candidate = dict(candidates[item.index])
                candidate["rerank_score"] = item.relevance_score
                reranked.append(candidate)
            return reranked
        except Exception as e:
            logger.warning("Voyage reranking failed, using RRF order: %s", e)
            return candidates[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_FINAL_COUNT,
        use_rerank: bool = True,
        filter_metadata: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        """完整混合检索流水线。

        Args:
            query: 自然语言查询
            top_k: 最终返回结果数量
            use_rerank: 是否启用 Voyage 重排序（需要 VOYAGE_API_KEY）
            filter_metadata: ChromaDB 元数据过滤条件，如 {"doc_type": "news"}

        Returns:
            RetrievalResult 列表，按相关性降序排列
        """
        candidate_count = max(top_k * 4, DEFAULT_CANDIDATE_COUNT)

        # Stage 1a: 密集向量检索
        dense_results = self._store.query(
            query_text=query,
            n_results=candidate_count,
            where=filter_metadata,
        )

        # Stage 1b: BM25 稀疏检索（应用与密集检索相同的元数据过滤）
        sparse_results = self._sparse_search(
            query, n_results=candidate_count, filter_metadata=filter_metadata
        )

        if not dense_results and not sparse_results:
            return []

        # Stage 1c: RRF 融合
        fused = _rrf_fuse(dense_results, sparse_results)

        # 构建 id → result 查找表（优先使用密集检索的元数据）
        id_to_result: dict[str, dict] = {}
        for r in dense_results:
            id_to_result[r["id"]] = r
        for r in sparse_results:
            if r["id"] not in id_to_result:
                id_to_result[r["id"]] = r

        candidates = []
        for doc_id, rrf_score in fused[:candidate_count]:
            if doc_id in id_to_result:
                result = dict(id_to_result[doc_id])
                result["rrf_score"] = rrf_score
                candidates.append(result)

        # Stage 2: 可选 Voyage 重排序
        if use_rerank and self._voyage_key:
            final = self._rerank_with_voyage(query, candidates, top_k=top_k)
            method = "reranked"
        else:
            final = candidates[:top_k]
            method = "hybrid" if (dense_results and sparse_results) else "dense"

        return [
            RetrievalResult(
                document=r["document"],
                metadata=r.get("metadata", {}),
                score=r.get("rerank_score", r.get("rrf_score", 0.0)),
                retrieval_method=method,
            )
            for r in final
        ]


# ── 模块级单例 ────────────────────────────────────────────────────────────────
_retriever: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """惰性初始化单例检索器。"""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
