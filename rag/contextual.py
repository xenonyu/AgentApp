"""
Contextual Retrieval — 基于 Azure AI Foundry 实现。

核心思路：
  单独的 chunk 嵌入时缺乏上下文，导致检索精度低。
  例如 "The return code was 429" 在 "速率限制" 章节和 "认证错误" 章节含义完全不同。
  解决方法：用轻量模型为每个 chunk 生成 1-3 句上下文前缀，
  将前缀拼接到 chunk 前再嵌入，使 chunk 在语义空间中更具辨识度。

实现特点：
- 使用 asyncio.gather + Semaphore 并发生成，5 并发下 20 个 chunk 约 4s（vs 顺序 ~20s）
- 任意 chunk 失败时优雅降级，返回原始文本
- 文档截断至 8000 chars，控制每次 API 调用的上下文窗口成本
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

# [原 Claude] import anthropic
# [改 Foundry] 换用 azure-ai-inference SDK，同时提供同步/异步两个客户端
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.aio import ChatCompletionsClient as AsyncChatCompletionsClient
from azure.ai.inference.models import UserMessage
from azure.core.credentials import AzureKeyCredential

logger = logging.getLogger(__name__)

# [原 Claude] CONTEXT_MODEL = os.getenv("CONTEXT_MODEL", "claude-haiku-4-5-20251001")
# [改 Foundry] 默认模型从 Claude Haiku → gpt-4o-mini（同样快速经济）
CONTEXT_MODEL = os.getenv("CONTEXT_MODEL", "gpt-4o-mini")


# [原 Claude] 直接 anthropic.Anthropic() / anthropic.AsyncAnthropic() 即可，无需 endpoint
# [改 Foundry] 需要显式传入 endpoint + AzureKeyCredential，因此封装为工厂函数
def _make_sync_client() -> ChatCompletionsClient:
    return ChatCompletionsClient(
        endpoint=os.environ["AZURE_AI_ENDPOINT"],
        credential=AzureKeyCredential(os.environ["AZURE_AI_API_KEY"]),
    )


def _make_async_client() -> AsyncChatCompletionsClient:
    return AsyncChatCompletionsClient(
        endpoint=os.environ["AZURE_AI_ENDPOINT"],
        credential=AzureKeyCredential(os.environ["AZURE_AI_API_KEY"]),
    )

_CONTEXT_PROMPT = """\
<document>
{document}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Please give a short succinct context (1-3 sentences) to situate this chunk \
within the overall document for the purposes of improving search retrieval. \
Answer only with the succinct context and nothing else."""


# [原 Claude] def generate_chunk_context(..., client: Optional[anthropic.Anthropic] = None)
# [改 Foundry] 参数类型改为 Optional[ChatCompletionsClient]
def generate_chunk_context(
    document_text: str,
    chunk_text: str,
    client: Optional[ChatCompletionsClient] = None,
) -> str:
    """为单个 chunk 生成上下文前缀（同步版本）。

    返回格式："{context_prefix}\\n\\n{original_chunk}"
    失败时优雅降级，直接返回原始 chunk。
    """
    if client is None:
        # [原 Claude] client = anthropic.Anthropic()
        client = _make_sync_client()

    try:
        # [原 Claude] message = client.messages.create(model=..., messages=[{"role":"user", "content":...}])
        # [改 Foundry] client.complete()，消息用 UserMessage 对象而非 dict
        response = client.complete(
            model=CONTEXT_MODEL,
            max_tokens=150,
            messages=[
                UserMessage(
                    content=_CONTEXT_PROMPT.format(
                        document=document_text[:8000],
                        chunk=chunk_text,
                    )
                )
            ],
        )
        # [原 Claude] context = message.content[0].text.strip()
        # [改 Foundry] 响应结构改为 OpenAI 风格 choices[0].message.content
        context = response.choices[0].message.content.strip()
        return f"{context}\n\n{chunk_text}"
    except Exception as e:
        logger.warning("Context generation failed for chunk, using original: %s", e)
        return chunk_text


# [原 Claude] async def _enrich_single_async(..., client: anthropic.AsyncAnthropic, ...)
# [改 Foundry] 参数类型改为 AsyncChatCompletionsClient（azure-ai-inference 的异步客户端）
async def _enrich_single_async(
    document_text: str,
    chunk_text: str,
    client: AsyncChatCompletionsClient,
    semaphore: asyncio.Semaphore,
) -> str:
    """异步生成单个 chunk 的上下文前缀（带并发限制）。"""
    async with semaphore:
        try:
            # [原 Claude] await client.messages.create(messages=[{"role":"user", "content":...}])
            # [改 Foundry] await client.complete()，消息用 UserMessage 对象
            response = await client.complete(
                model=CONTEXT_MODEL,
                max_tokens=150,
                messages=[
                    UserMessage(
                        content=_CONTEXT_PROMPT.format(
                            document=document_text[:8000],
                            chunk=chunk_text,
                        )
                    )
                ],
            )
            # [原 Claude] message.content[0].text.strip()
            # [改 Foundry] choices[0].message.content.strip()
            context = response.choices[0].message.content.strip()
            return f"{context}\n\n{chunk_text}"
        except Exception as e:
            logger.warning("Async context generation failed, using original: %s", e)
            return chunk_text


def enrich_chunks_with_context(
    document_text: str,
    chunks: list[str],
    max_concurrent: int = 5,
) -> list[str]:
    """批量为所有 chunk 生成上下文前缀。

    # [原 Claude] 使用 asyncio.gather 并发调用 Claude Haiku
    # [改 Foundry] 使用 asyncio.gather 并发调用 Azure AI Foundry（默认 gpt-4o-mini）
    通过 Semaphore 控制最大并发数，在速度和 API 限速之间取得平衡。

    Args:
        # [原 Claude] document_text: 完整文档文本（为 Claude 提供上下文参考窗口）
        document_text: 完整文档文本（为模型提供上下文参考窗口）
        chunks: 待增强的 chunk 文本列表
        max_concurrent: 最大并发 API 调用数，默认 5

    Returns:
        增强后的 chunk 列表，顺序与输入一致
    """
    if not chunks:
        return chunks

    async def _run_all() -> list[str]:
        # [原 Claude] client = anthropic.AsyncAnthropic()
        # [改 Foundry] _make_async_client() 封装了 endpoint + credential
        client = _make_async_client()
        semaphore = asyncio.Semaphore(max_concurrent)
        tasks = [
            _enrich_single_async(document_text, chunk, client, semaphore)
            for chunk in chunks
        ]
        return list(await asyncio.gather(*tasks))

    return asyncio.run(_run_all())
