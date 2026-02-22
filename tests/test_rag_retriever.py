"""rag/retriever.py 单元测试。使用 ChromaDB EphemeralClient + FakeEmbeddingProvider。

测试使用确定性随机向量（FakeEmbeddingProvider），避免加载真实 embedding 模型：
- 测试运行更快（无模型下载/推理）
- 测试完全离线，无 API 依赖
- 随机向量足够验证检索流程的正确性
"""
import hashlib
import struct

import chromadb
import pytest

from rag.embeddings import EmbeddingProvider
from rag.retriever import HybridRetriever, RetrievalResult, _rrf_fuse
from rag.vector_store import KnowledgeBaseVectorStore


class FakeEmbeddingProvider(EmbeddingProvider):
    """测试用确定性伪 embedding 提供商。

    基于文本内容的 SHA256 生成确定性向量，维度 64。
    相同文本产生相同向量，不同文本产生不同向量。
    """

    DIM = 64

    def _text_to_vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        # 将 32 字节 digest 重复填充到 DIM 个 float
        floats = []
        for i in range(self.DIM):
            byte = digest[i % len(digest)]
            floats.append((byte / 255.0) * 2 - 1)  # 归一化到 [-1, 1]
        return floats

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._text_to_vector(text)

    @property
    def dimension(self) -> int:
        return self.DIM


# ── fixtures ──────────────────────────────────────────────────────────────────

def _make_store() -> KnowledgeBaseVectorStore:
    """创建独立的 EphemeralClient 存储实例，每次调用产生隔离的集合。"""
    import uuid
    provider = FakeEmbeddingProvider()
    client = chromadb.EphemeralClient()
    # 使用唯一集合名称，防止同一进程内的 EphemeralClient 共享状态
    collection = client.get_or_create_collection(
        f"test_kb_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )
    store = KnowledgeBaseVectorStore.__new__(KnowledgeBaseVectorStore)
    store._provider = provider
    store._client = client
    store._collection = collection
    return store


@pytest.fixture
def ephemeral_store():
    """空的测试向量存储。"""
    return _make_store()


@pytest.fixture
def store_with_docs():
    """预填入 3 条文档的测试向量存储（独立实例，不依赖 ephemeral_store）。"""
    ephemeral_store = _make_store()
    texts = [
        "Retrieval Augmented Generation combines vector search with language models.",
        "BM25 is a classic keyword-based ranking algorithm used in information retrieval.",
        "Python is a high-level programming language known for readability and versatility.",
    ]
    metadatas = [
        {"source_id": "doc_rag", "source_title": "RAG Notes",
         "chunk_index": 0, "doc_type": "note", "ingested_at": "2026-01-01"},
        {"source_id": "doc_bm25", "source_title": "BM25 Notes",
         "chunk_index": 0, "doc_type": "note", "ingested_at": "2026-01-01"},
        {"source_id": "doc_py", "source_title": "Python Notes",
         "chunk_index": 0, "doc_type": "note", "ingested_at": "2026-01-01"},
    ]
    ephemeral_store.add_chunks(texts, metadatas)
    return ephemeral_store


# ── RRF 算法单元测试 ──────────────────────────────────────────────────────────

class TestRRFFuse:
    def test_document_top_in_both_rankers_wins(self):
        dense  = [{"id": "doc_a"}, {"id": "doc_b"}, {"id": "doc_c"}]
        sparse = [{"id": "doc_a"}, {"id": "doc_c"}, {"id": "doc_b"}]
        result = _rrf_fuse(dense, sparse)
        assert result[0][0] == "doc_a"

    def test_rrf_k60_makes_adjacent_ranks_close(self):
        """k=60 时 rank-1 和 rank-2 的 RRF 分差应 < 1%。"""
        dense  = [{"id": "doc_a"}, {"id": "doc_b"}]
        sparse = [{"id": "doc_b"}, {"id": "doc_a"}]
        scores = dict(_rrf_fuse(dense, sparse))
        diff = abs(scores["doc_a"] - scores["doc_b"])
        assert diff < 0.01

    def test_disjoint_result_sets_both_appear(self):
        dense  = [{"id": "doc_a"}]
        sparse = [{"id": "doc_b"}]
        result = _rrf_fuse(dense, sparse)
        ids = [r[0] for r in result]
        assert "doc_a" in ids
        assert "doc_b" in ids

    def test_empty_inputs_return_empty(self):
        assert _rrf_fuse([], []) == []

    def test_single_ranker_still_works(self):
        dense = [{"id": "doc_a"}, {"id": "doc_b"}]
        result = _rrf_fuse(dense, [])
        assert result[0][0] == "doc_a"

    def test_scores_are_positive(self):
        dense  = [{"id": "x"}, {"id": "y"}]
        sparse = [{"id": "y"}, {"id": "x"}]
        for _, score in _rrf_fuse(dense, sparse):
            assert score > 0


# ── HybridRetriever 测试 ──────────────────────────────────────────────────────

class TestHybridRetriever:
    def test_retrieve_returns_results(self, store_with_docs):
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        results = retriever.retrieve("vector search and language models", top_k=2)
        assert len(results) >= 1
        assert all(isinstance(r, RetrievalResult) for r in results)

    def test_retrieve_respects_top_k(self, store_with_docs):
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        results = retriever.retrieve("any query", top_k=1)
        assert len(results) <= 1

    def test_retrieve_empty_store_returns_empty(self, ephemeral_store):
        retriever = HybridRetriever(vector_store=ephemeral_store, voyage_api_key=None)
        results = retriever.retrieve("any query", top_k=5)
        assert results == []

    def test_reranking_skipped_without_api_key(self, store_with_docs):
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        results = retriever.retrieve("retrieval", top_k=2, use_rerank=True)
        # 无 API Key 时不应报错，且 method 不是 "reranked"
        assert all(r.retrieval_method != "reranked" for r in results)

    def test_bm25_index_empty_graceful_degradation(self, store_with_docs):
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        retriever._bm25 = None  # 强制清空 BM25 索引
        retriever._bm25_docs = []
        results = retriever.retrieve("retrieval", top_k=2)
        # 应回退到仅密集检索，不报错
        assert isinstance(results, list)

    def test_result_has_required_fields(self, store_with_docs):
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        results = retriever.retrieve("BM25 keyword ranking", top_k=1)
        if results:
            r = results[0]
            assert isinstance(r.document, str)
            assert isinstance(r.metadata, dict)
            assert isinstance(r.score, float)
            assert isinstance(r.retrieval_method, str)

    def test_refresh_bm25_index(self, store_with_docs):
        """ingest 新文档后刷新 BM25 索引不报错。"""
        retriever = HybridRetriever(vector_store=store_with_docs, voyage_api_key=None)
        # 添加新文档
        store_with_docs.add_chunks(
            ["New document about RAG evaluation metrics."],
            [{"source_id": "doc_eval", "source_title": "Eval Notes",
              "chunk_index": 0, "doc_type": "note", "ingested_at": "2026-01-02"}],
        )
        retriever.refresh_bm25_index()
        assert len(retriever._bm25_docs) == 4  # 原 3 + 新 1
