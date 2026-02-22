"""
ChromaDB 向量存储封装。

设计要点：
- PersistentClient：数据落盘，重启后不丢失（区别于 EphemeralClient）
- hnsw:space=cosine：余弦相似度，对文档长度归一化（优于 L2）
- source_id 元数据：稳定标识符，支持按来源文档批量删除/更新
- 模块级单例：进程内只创建一个 ChromaDB 连接（线程安全，ChromaDB 内置锁）
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import chromadb
from chromadb import Collection

from rag.embeddings import EmbeddingProvider, get_embedding_provider

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "knowledge_base")


class KnowledgeBaseVectorStore:
    """ChromaDB 持久化向量存储。

    元数据 schema：
        source_id       str  - SHA256[:16] 内容哈希，唯一标识来源文档
        source_title    str  - 人类可读的文档标题
        chunk_index     int  - chunk 在文档中的序号（0-based）
        doc_type        str  - "note" | "news" | "article" | "code"
        ingested_at     str  - ISO 8601 时间戳
        strategy        str  - 使用的分块策略名称
    """

    def __init__(
        self,
        embedding_provider: Optional[EmbeddingProvider] = None,
        path: str = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self._provider = embedding_provider or get_embedding_provider()
        self._client = chromadb.PersistentClient(path=path)
        # get_or_create_collection 是幂等的，每次启动安全调用
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Vector store ready: collection=%s, count=%d",
            collection_name,
            self._collection.count(),
        )

    def add_chunks(
        self,
        chunks: list[str],
        metadatas: list[dict],
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """批量嵌入并写入 chunks。

        Args:
            chunks: 已处理（含 Contextual 前缀）的 chunk 文本列表
            metadatas: 与 chunks 一一对应的元数据
            ids: 自定义 ID 列表；为 None 时自动生成 source_id_chunk_N

        Returns:
            实际写入的 ID 列表
        """
        if not chunks:
            return []

        if ids is None:
            ids = [
                f"{m.get('source_id', 'unknown')}_chunk_{m.get('chunk_index', i)}"
                for i, m in enumerate(metadatas)
            ]

        embeddings = self._provider.embed_documents(chunks)
        self._collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        return ids

    def query(
        self,
        query_text: str,
        n_results: int = 10,
        where: Optional[dict] = None,
    ) -> list[dict]:
        """密集向量检索。

        Returns:
            结果列表，每项含 id, document, metadata, distance
        """
        if self._collection.count() == 0:
            return []

        n_results = min(n_results, self._collection.count())
        query_embedding = self._provider.embed_query(query_text)

        kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        output = []
        for i, doc_id in enumerate(results["ids"][0]):
            output.append(
                {
                    "id": doc_id,
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return output

    def delete_by_source(self, source_id: str) -> int:
        """删除指定来源文档的全部 chunks。

        Returns:
            删除的 chunk 数量
        """
        results = self._collection.get(
            where={"source_id": source_id},
            include=[],
        )
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def get_all_sources(self) -> list[dict]:
        """返回知识库中所有来源文档（按 source_id 去重）。"""
        results = self._collection.get(include=["metadatas"])
        seen: dict[str, dict] = {}
        for meta in results["metadatas"]:
            sid = meta.get("source_id")
            if sid and sid not in seen:
                seen[sid] = {
                    "source_id": sid,
                    "title": meta.get("source_title", "Untitled"),
                    "doc_type": meta.get("doc_type", "note"),
                    "ingested_at": meta.get("ingested_at", ""),
                }
        return list(seen.values())

    def get_documents_by_source(self, source_id: str) -> list[dict]:
        """获取指定来源的所有 chunks（用于调试和验证）。"""
        results = self._collection.get(
            where={"source_id": source_id},
            include=["documents", "metadatas"],
        )
        return [
            {"id": id_, "document": doc, "metadata": meta}
            for id_, doc, meta in zip(
                results["ids"], results["documents"], results["metadatas"]
            )
        ]

    def count(self) -> int:
        """返回知识库中的总 chunk 数量。"""
        return self._collection.count()


# ── 模块级单例 ────────────────────────────────────────────────────────────────
_store: Optional[KnowledgeBaseVectorStore] = None


def get_vector_store() -> KnowledgeBaseVectorStore:
    """惰性初始化单例向量存储。进程内只创建一次 ChromaDB 连接。"""
    global _store
    if _store is None:
        _store = KnowledgeBaseVectorStore()
    return _store
