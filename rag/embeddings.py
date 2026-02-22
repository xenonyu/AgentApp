"""
可插拔 Embedding 提供商模块。

设计原则：
- EmbeddingProvider ABC 定义统一接口，下游模块与具体提供商解耦
- 工厂函数 get_embedding_provider() 是系统中唯一的提供商决策点
- 有 AZURE_AI_EMBEDDING_MODEL → Azure AI Foundry Embedding，质量更高
- 无配置 → ChromaDB 内置 all-MiniLM-L6-v2，本地运行零成本

注意：
- ABC 而非 Protocol：显式约束 dimension 属性，防止维度不匹配导致 ChromaDB 集合初始化失败
- Azure AI Foundry 支持 text-embedding-3-large（3072 维）等多种 embedding 模型
- 首次调用时会从 Azure AI Foundry 获取模型维度，确保与 ChromaDB 集合维度一致
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Embedding 提供商抽象基类。所有实现必须遵守此接口。"""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入文档（索引时使用）。"""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """嵌入单条查询（检索时使用）。"""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度，用于 ChromaDB 集合初始化验证。"""
        ...


class AzureAIEmbeddingProvider(EmbeddingProvider):
    """Azure AI Foundry Embedding，支持 text-embedding-3-large 等模型。

    通过 AZURE_AI_EMBEDDING_MODEL 环境变量指定模型名称。
    维度由首次调用时自动探测，与 ChromaDB 集合初始化保持一致。
    批次大小 96 可在吞吐量与 API 限速之间取得平衡。
    """

    BATCH_SIZE = 96
    # 常见模型维度映射（用于快速初始化，不依赖 API 调用）
    _KNOWN_DIMENSIONS: dict[str, int] = {
        "text-embedding-3-large": 3072,
        "text-embedding-3-small": 1536,
        "text-embedding-ada-002": 1536,
        "cohere-embed-v3-english": 1024,
        "cohere-embed-v3-multilingual": 1024,
    }

    def __init__(self, model_name: str) -> None:
        from azure.ai.inference import EmbeddingsClient
        from azure.core.credentials import AzureKeyCredential

        self._model = model_name
        self._client = EmbeddingsClient(
            endpoint=os.environ["AZURE_AI_ENDPOINT"],
            credential=AzureKeyCredential(os.environ["AZURE_AI_API_KEY"]),
        )
        self._dimension: int | None = self._KNOWN_DIMENSIONS.get(model_name)

    def _ensure_dimension(self, sample_embedding: list[float]) -> None:
        if self._dimension is None:
            self._dimension = len(sample_embedding)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            result = self._client.embed(input=batch, model=self._model)
            embeddings = [item.embedding for item in result.data]
            if all_embeddings == [] and embeddings:
                self._ensure_dimension(embeddings[0])
            all_embeddings.extend(embeddings)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        result = self._client.embed(input=[text], model=self._model)
        embedding = result.data[0].embedding
        self._ensure_dimension(embedding)
        return embedding

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # 触发一次探测
            self.embed_query("probe")
        return self._dimension  # type: ignore[return-value]


class ChromaDefaultEmbeddingProvider(EmbeddingProvider):
    """ChromaDB 内置 all-MiniLM-L6-v2 embedding。

    无需 API Key，完全本地运行（通过 onnxruntime 推理）。
    维度 384，质量略低于 Voyage AI，但适合演示和离线场景。
    ChromaDB 内部已处理模型加载和缓存，这里仅作接口适配。
    """

    DIMENSION = 384

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        self._fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(e) for e in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(self._fn([text])[0])

    @property
    def dimension(self) -> int:
        return self.DIMENSION


def get_embedding_provider() -> EmbeddingProvider:
    """工厂函数：根据环境变量选择 embedding 提供商。

    优先级：AZURE_AI_EMBEDDING_MODEL 存在 → AzureAIEmbeddingProvider
           否则                           → ChromaDefaultEmbeddingProvider
    """
    model_name = os.getenv("AZURE_AI_EMBEDDING_MODEL")
    if model_name:
        logger.info("Embedding provider: Azure AI Foundry (%s)", model_name)
        return AzureAIEmbeddingProvider(model_name=model_name)
    logger.info("Embedding provider: ChromaDB built-in (all-MiniLM-L6-v2)")
    return ChromaDefaultEmbeddingProvider()
