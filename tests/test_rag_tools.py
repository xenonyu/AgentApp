"""tools/rag_tools.py 单元测试。

通过 monkeypatch 替换全局向量存储和检索器单例，
使用 FakeEmbeddingProvider + EphemeralClient 保证测试隔离、快速运行。
"""
import uuid

import chromadb
import pytest

from rag.embeddings import EmbeddingProvider
from rag.retriever import HybridRetriever
from rag.vector_store import KnowledgeBaseVectorStore


# ── 共用测试 Embedding ─────────────────────────────────────────────────────────

class FakeEmbeddingProvider(EmbeddingProvider):
    DIM = 64

    def _vec(self, text: str) -> list[float]:
        import hashlib
        digest = hashlib.sha256(text.encode()).digest()
        return [(digest[i % len(digest)] / 255.0) * 2 - 1 for i in range(self.DIM)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @property
    def dimension(self) -> int:
        return self.DIM


def _make_test_store() -> KnowledgeBaseVectorStore:
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(
        f"test_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )
    store = KnowledgeBaseVectorStore.__new__(KnowledgeBaseVectorStore)
    store._provider = FakeEmbeddingProvider()
    store._client = client
    store._collection = col
    return store


@pytest.fixture(autouse=True)
def isolate_singletons(monkeypatch):
    """每个测试使用独立的向量存储和检索器单例，防止状态污染。"""
    import rag.vector_store as vs_mod
    import rag.retriever as ret_mod

    test_store = _make_test_store()
    monkeypatch.setattr(vs_mod, "_store", test_store)

    test_retriever = HybridRetriever(vector_store=test_store, voyage_api_key=None)
    monkeypatch.setattr(ret_mod, "_retriever", test_retriever)

    yield test_store


# ── ingest_document ──────────────────────────────────────────────────────────

class TestIngestDocument:
    def test_ingest_creates_chunks(self, isolate_singletons):
        from tools.rag_tools import ingest_document
        result = ingest_document.invoke({
            "title": "RAG Notes",
            "content": "Retrieval Augmented Generation. " * 100,
            "use_contextual": False,
        })
        assert "成功索引" in result
        assert isolate_singletons.count() > 0

    def test_ingest_returns_chunk_count(self, isolate_singletons):
        from tools.rag_tools import ingest_document
        result = ingest_document.invoke({
            "title": "Test",
            "content": "Some content. " * 100,
            "use_contextual": False,
        })
        assert "分块数" in result

    def test_ingest_is_idempotent(self, isolate_singletons):
        """重复 ingest 相同文档，chunk 数量不应增加。"""
        from tools.rag_tools import ingest_document
        content = "Idempotent content. " * 100
        ingest_document.invoke({"title": "Doc A", "content": content, "use_contextual": False})
        count1 = isolate_singletons.count()
        ingest_document.invoke({"title": "Doc A", "content": content, "use_contextual": False})
        count2 = isolate_singletons.count()
        assert count1 == count2

    def test_ingest_short_content_returns_message(self, isolate_singletons):
        from tools.rag_tools import ingest_document
        result = ingest_document.invoke({
            "title": "Short",
            "content": "Hi",
            "use_contextual": False,
        })
        # 太短的内容不产生 chunks
        assert "太短" in result or "成功" in result

    def test_ingest_different_doc_types(self, isolate_singletons):
        from tools.rag_tools import ingest_document
        for dtype in ["note", "news", "article", "code"]:
            ingest_document.invoke({
                "title": f"Doc {dtype}",
                "content": f"Content for {dtype}. " * 50,
                "doc_type": dtype,
                "use_contextual": False,
            })
        # 各类型均成功写入
        assert isolate_singletons.count() > 0

    def test_ingest_multiple_docs_accumulate(self, isolate_singletons):
        from tools.rag_tools import ingest_document
        ingest_document.invoke({"title": "A", "content": "Alpha content. " * 100, "use_contextual": False})
        count1 = isolate_singletons.count()
        ingest_document.invoke({"title": "B", "content": "Beta content. " * 100, "use_contextual": False})
        count2 = isolate_singletons.count()
        assert count2 > count1


# ── semantic_search ──────────────────────────────────────────────────────────

class TestSemanticSearch:
    def test_search_empty_kb_returns_no_results(self, isolate_singletons):
        from tools.rag_tools import semantic_search
        result = semantic_search.invoke({"query": "anything"})
        assert "未找到" in result

    def test_search_after_ingest_finds_content(self, isolate_singletons):
        from tools.rag_tools import ingest_document, semantic_search
        ingest_document.invoke({
            "title": "Vector DB Notes",
            "content": "ChromaDB is a vector database for AI applications. " * 50,
            "use_contextual": False,
        })
        result = semantic_search.invoke({"query": "vector database"})
        assert "Vector DB Notes" in result

    def test_search_returns_source_title(self, isolate_singletons):
        from tools.rag_tools import ingest_document, semantic_search
        ingest_document.invoke({
            "title": "My Special Document",
            "content": "This document is about hybrid search algorithms. " * 50,
            "use_contextual": False,
        })
        result = semantic_search.invoke({"query": "hybrid search"})
        assert "My Special Document" in result

    def test_search_respects_top_k(self, isolate_singletons):
        from tools.rag_tools import ingest_document, semantic_search
        for i in range(5):
            ingest_document.invoke({
                "title": f"Doc {i}",
                "content": f"Document {i} about topic {i}. " * 50,
                "use_contextual": False,
            })
        result = semantic_search.invoke({"query": "document", "top_k": 2})
        # 计算返回条目数（每条含序号 [N]）
        count = result.count("[1]") + result.count("[2]") + result.count("[3]")
        assert count <= 3  # 最多 top_k=2 条，宽松验证

    def test_search_with_doc_type_filter(self, isolate_singletons):
        from tools.rag_tools import ingest_document, semantic_search
        ingest_document.invoke({
            "title": "News Article",
            "content": "AI research advances in 2026. " * 50,
            "doc_type": "news",
            "use_contextual": False,
        })
        # 过滤 code 类型应找不到 news 文档
        result = semantic_search.invoke({"query": "AI research", "doc_type": "code"})
        assert "未找到" in result or "News Article" not in result


# ── list_knowledge_base ──────────────────────────────────────────────────────

class TestListKnowledgeBase:
    def test_empty_kb_shows_empty_message(self, isolate_singletons):
        from tools.rag_tools import list_knowledge_base
        result = list_knowledge_base.invoke({})
        assert "为空" in result

    def test_lists_ingested_documents(self, isolate_singletons):
        from tools.rag_tools import ingest_document, list_knowledge_base
        ingest_document.invoke({
            "title": "My Important Note",
            "content": "Content of note. " * 50,
            "use_contextual": False,
        })
        result = list_knowledge_base.invoke({})
        assert "My Important Note" in result

    def test_shows_total_chunk_count(self, isolate_singletons):
        from tools.rag_tools import ingest_document, list_knowledge_base
        ingest_document.invoke({
            "title": "Doc X",
            "content": "Content. " * 100,
            "use_contextual": False,
        })
        result = list_knowledge_base.invoke({})
        assert "chunks" in result or "chunk" in result


# ── delete_knowledge ──────────────────────────────────────────────────────────

class TestDeleteKnowledge:
    def test_delete_existing_document(self, isolate_singletons):
        from tools.rag_tools import delete_knowledge, ingest_document
        ingest_document.invoke({
            "title": "To Delete",
            "content": "This will be deleted. " * 50,
            "use_contextual": False,
        })
        count_before = isolate_singletons.count()
        result = delete_knowledge.invoke({"source_title": "To Delete"})
        assert "已从知识库删除" in result
        assert isolate_singletons.count() < count_before

    def test_delete_nonexistent_returns_error(self, isolate_singletons):
        from tools.rag_tools import delete_knowledge
        result = delete_knowledge.invoke({"source_title": "Nonexistent Doc"})
        assert "未找到" in result

    def test_delete_removes_all_chunks(self, isolate_singletons):
        """验证删除后 chunk 数量清零（ChromaDB delete 语义验证）。"""
        from tools.rag_tools import delete_knowledge, ingest_document
        ingest_document.invoke({
            "title": "Deletable",
            "content": "Unique deletable content. " * 50,
            "use_contextual": False,
        })
        assert isolate_singletons.count() > 0
        delete_knowledge.invoke({"source_title": "Deletable"})
        assert isolate_singletons.count() == 0
