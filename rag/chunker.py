"""
文档分块模块。

提供多种分块策略，适配不同内容类型。
默认使用 RecursiveCharacterTextSplitter，分隔符优先级：
  段落(\n\n) > 行(\n) > 句号('. ') > 空格(' ')

chunk_size 以字符数计，近似 token 数 = 字符数 / 4。
生产环境可替换为 tiktoken 精确计数。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language


class ChunkStrategy(str, Enum):
    RECURSIVE = "recursive"
    CODE_PYTHON = "code_python"
    CODE_MARKDOWN = "code_markdown"


@dataclass
class Chunk:
    text: str
    chunk_index: int
    strategy: str


def chunk_text(
    text: str,
    strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """将文本按指定策略分块。

    Args:
        text: 待分块的原始文本
        strategy: 分块策略
        chunk_size: 目标 chunk 大小（token 近似，实际以字符数 ×4 计算）
        chunk_overlap: 相邻 chunk 的重叠大小（保证跨 chunk 边界的上下文连续性）

    Returns:
        Chunk 列表，按文档顺序排列
    """
    char_size = chunk_size * 4
    char_overlap = chunk_overlap * 4

    if strategy == ChunkStrategy.CODE_PYTHON:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=char_size,
            chunk_overlap=char_overlap,
        )
    elif strategy == ChunkStrategy.CODE_MARKDOWN:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=char_overlap,
            separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " "],
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=char_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    splits = splitter.create_documents([text])
    return [
        Chunk(
            text=split.page_content,
            chunk_index=i,
            strategy=strategy.value,
        )
        for i, split in enumerate(splits)
    ]


def detect_strategy(content: str, title: str = "") -> ChunkStrategy:
    """根据内容特征自动选择最合适的分块策略。

    启发式规则：
    - 含 Python 代码块或以 def/class 开头 → CODE_PYTHON
    - 含多个 Markdown 二级标题 → CODE_MARKDOWN
    - 否则 → RECURSIVE（通用散文）
    """
    if "```python" in content or content.strip().startswith(("def ", "class ")):
        return ChunkStrategy.CODE_PYTHON
    if content.count("\n##") >= 2:
        return ChunkStrategy.CODE_MARKDOWN
    return ChunkStrategy.RECURSIVE
