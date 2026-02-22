"""
RAG 知识库 LangGraph 工具。

4 个工具：
  ingest_document   - 文档 → 分块 → Contextual 增强 → 嵌入 → 存储
  semantic_search   - 混合检索（密集 + BM25 + RRF + 可选重排序）
  list_knowledge_base - 列出知识库中所有来源文档
  delete_knowledge  - 按标题删除文档及其全部 chunks

设计原则：
- 所有工具返回用户友好的字符串，不向 LLM 抛出异常
- ingest_document 幂等：重复写入同一文档覆盖旧 chunks（不产生重复）
- source_id 由内容 SHA256[:16] 生成，保证稳定性
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


def _stable_source_id(title: str, content: str) -> str:
    """基于标题 + 内容生成稳定的 source_id（SHA256 前 16 字节 hex）。

    相同内容产生相同 ID，支持幂等 re-ingest（先删旧 chunks 再写新 chunks）。
    """
    return hashlib.sha256(f"{title}::{content}".encode()).hexdigest()[:16]


@tool
def ingest_document(
    title: str,
    content: str,
    doc_type: str = "note",
    use_contextual: bool = True,
) -> str:
    """将文档索引到 RAG 知识库。

    流程：分块 → Contextual Retrieval 增强（可选）→ 嵌入 → 写入向量数据库。
    重复索引同一文档时会覆盖旧 chunks（幂等操作，不产生重复）。

    Args:
        title: 文档标题，作为来源标识
        content: 文档全文内容
        doc_type: 文档类型，"note"（笔记）| "news"（新闻）| "article"（文章）| "code"（代码）
        use_contextual: 是否启用 Contextual Retrieval 增强（需要 ANTHROPIC_API_KEY，
                        设为 False 可加速批量索引）

    Returns:
        索引摘要，包含 chunk 数量、分块策略和 source_id
    """
    try:
        from rag.chunker import chunk_text, detect_strategy
        from rag.contextual import enrich_chunks_with_context
        from rag.vector_store import get_vector_store

        store = get_vector_store()

        # Step 1: 分块
        strategy = detect_strategy(content, title)
        chunks = chunk_text(content, strategy=strategy)
        chunk_texts = [c.text for c in chunks]

        if not chunk_texts:
            return f"文档「{title}」内容太短，无需分块索引。"

        # Step 2: Contextual Retrieval 增强（内容足够长时才值得增强）
        enriched = False
        if use_contextual and len(content) > 200:
            logger.info("Enriching %d chunks with context for '%s'", len(chunk_texts), title)
            chunk_texts = enrich_chunks_with_context(content, chunk_texts)
            enriched = True

        # Step 3: 生成稳定 source_id，删除旧 chunks（幂等）
        source_id = _stable_source_id(title, content)
        deleted = store.delete_by_source(source_id)
        if deleted > 0:
            logger.info("Replaced %d existing chunks for '%s'", deleted, title)

        # Step 4: 构建元数据并写入
        now = datetime.now().isoformat()
        metadatas = [
            {
                "source_id": source_id,
                "source_title": title,
                "chunk_index": c.chunk_index,
                "doc_type": doc_type,
                "ingested_at": now,
                "strategy": c.strategy,
            }
            for c in chunks
        ]
        store.add_chunks(chunk_texts, metadatas)

        # Step 5: 刷新 BM25 索引（保持混合检索同步）
        from rag.retriever import get_retriever
        get_retriever().refresh_bm25_index()

        return (
            f"成功索引「{title}」到知识库。\n"
            f"  分块数：{len(chunks)}\n"
            f"  分块策略：{strategy.value}\n"
            f"  Contextual 增强：{'已启用' if enriched else '已跳过'}\n"
            f"  Source ID：{source_id}\n"
            f"  知识库总 chunk 数：{store.count()}"
        )

    except Exception as e:
        logger.exception("Failed to ingest document '%s'", title)
        return f"❌ 索引失败「{title}」：{e}"


@tool
def semantic_search(
    query: str,
    top_k: int = 5,
    doc_type: str = "",
) -> str:
    """在知识库中进行语义搜索（混合检索）。

    使用密集向量检索 + BM25 稀疏检索，通过 RRF 融合排序，
    比纯关键词搜索更智能：能理解语义相关性，即使关键词不完全匹配也能找到相关内容。
    有 VOYAGE_API_KEY 时自动启用 Voyage 交叉编码器重排序，进一步提升精度。

    Args:
        query: 自然语言查询语句
        top_k: 返回结果数量（1-10，默认 5）
        doc_type: 按文档类型过滤，"note" | "news" | "article" | "code" | ""（不过滤）

    Returns:
        格式化的检索结果，包含来源、得分、检索方法和内容摘要
    """
    try:
        from rag.retriever import get_retriever

        retriever = get_retriever()
        filter_meta = {"doc_type": doc_type} if doc_type else None
        results = retriever.retrieve(
            query=query,
            top_k=min(max(top_k, 1), 10),
            filter_metadata=filter_meta,
        )

        if not results:
            return f"🔍 知识库中未找到与「{query}」相关的内容。"

        method_label = {
            "dense": "密集向量",
            "hybrid": "混合检索",
            "reranked": "混合+重排序",
        }.get(results[0].retrieval_method, results[0].retrieval_method)

        lines = [f"找到 {len(results)} 条相关内容（{method_label}）：\n"]
        for i, result in enumerate(results, 1):
            meta = result.metadata
            title = meta.get("source_title", "未知来源")
            dtype = meta.get("doc_type", "")
            date = meta.get("ingested_at", "")[:10]
            score = f"{result.score:.4f}"
            snippet = result.document[:300]
            if len(result.document) > 300:
                snippet += "..."

            lines.append(
                f"[{i}] 【{title}】 {dtype} · {date} · 得分 {score}\n"
                f"    {snippet}\n"
            )

        return "\n".join(lines)

    except Exception as e:
        logger.exception("Semantic search failed for query '%s'", query)
        return f"❌ 搜索失败：{e}"


@tool
def list_knowledge_base() -> str:
    """列出知识库中所有已索引的文档。

    按来源文档去重展示（非 chunk 级别），包含文档类型和索引时间。

    Returns:
        知识库内容摘要，按索引时间倒序排列
    """
    try:
        from rag.vector_store import get_vector_store

        store = get_vector_store()
        total = store.count()

        if total == 0:
            return "📚 知识库为空。使用 ingest_document 添加内容。"

        sources = store.get_all_sources()
        if not sources:
            return f"📚 知识库共 {total} 个 chunks，来源索引不可用。"

        sources_sorted = sorted(
            sources,
            key=lambda x: x.get("ingested_at", ""),
            reverse=True,
        )

        lines = [f"📚 知识库：{len(sources_sorted)} 个文档，共 {total} 个 chunks\n"]
        for src in sources_sorted:
            dtype = src.get("doc_type", "")
            title = src.get("title", "未知")
            date = src.get("ingested_at", "")[:10]
            lines.append(f"  [{dtype}] {title}  {date}")

        return "\n".join(lines)

    except Exception as e:
        logger.exception("Failed to list knowledge base")
        return f"❌ 列出知识库失败：{e}"


@tool
def delete_knowledge(source_title: str) -> str:
    """从知识库删除指定文档及其全部 chunks。

    Args:
        source_title: 要删除的文档标题（需与索引时的 title 完全一致）

    Returns:
        删除结果，包含删除的 chunk 数量
    """
    try:
        from rag.vector_store import get_vector_store

        store = get_vector_store()

        # 通过标题查找 source_id
        results = store._collection.get(
            where={"source_title": source_title},
            include=["metadatas"],
        )

        if not results["ids"]:
            return f"❌ 知识库中未找到标题为「{source_title}」的文档。"

        source_id = results["metadatas"][0].get("source_id")
        if not source_id:
            return f"❌ 无法获取「{source_title}」的 source_id。"

        deleted = store.delete_by_source(source_id)

        # 刷新 BM25 索引
        from rag.retriever import get_retriever
        get_retriever().refresh_bm25_index()

        return (
            f"✅ 已从知识库删除「{source_title}」。\n"
            f"  删除 chunks：{deleted}\n"
            f"  知识库剩余 chunks：{store.count()}"
        )

    except Exception as e:
        logger.exception("Failed to delete '%s' from KB", source_title)
        return f"❌ 删除失败「{source_title}」：{e}"
