"""rag/chunker.py 单元测试。无外部依赖。"""
import pytest
from rag.chunker import Chunk, ChunkStrategy, chunk_text, detect_strategy


class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        chunks = chunk_text("Hello world.", ChunkStrategy.RECURSIVE)
        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert chunks[0].strategy == "recursive"

    def test_long_text_produces_multiple_chunks(self):
        # 生成足够长的文本触发分块（chunk_size=64 token ≈ 256 chars）
        long_text = ("这是一段很长的文字内容。" * 50)
        chunks = chunk_text(long_text, ChunkStrategy.RECURSIVE, chunk_size=64)
        assert len(chunks) > 1

    def test_chunk_index_is_sequential(self):
        long_text = "Sentence number %d ends here. " * 200
        chunks = chunk_text(long_text, ChunkStrategy.RECURSIVE, chunk_size=64)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_chunk_text_is_not_empty(self):
        long_text = "Word " * 500
        chunks = chunk_text(long_text, ChunkStrategy.RECURSIVE, chunk_size=64)
        for chunk in chunks:
            assert chunk.text.strip() != ""

    def test_strategy_recorded_on_chunk(self):
        chunks = chunk_text("Some text " * 200, ChunkStrategy.CODE_PYTHON, chunk_size=64)
        assert all(c.strategy == "code_python" for c in chunks)

    def test_markdown_strategy(self):
        md = "# Title\n\n" + ("Content paragraph. " * 100 + "\n\n") * 5
        chunks = chunk_text(md, ChunkStrategy.CODE_MARKDOWN, chunk_size=64)
        assert len(chunks) >= 1
        assert all(c.strategy == "code_markdown" for c in chunks)

    def test_empty_string_returns_empty_list(self):
        chunks = chunk_text("", ChunkStrategy.RECURSIVE)
        assert chunks == []

    def test_chunk_overlap_smaller_than_chunk_size(self):
        # 有 overlap 时，相邻 chunk 可能共享内容（不报错即可）
        text = "A B C D E F " * 200
        chunks = chunk_text(text, chunk_size=64, chunk_overlap=16)
        assert len(chunks) >= 1


class TestDetectStrategy:
    def test_detects_python_code_fence(self):
        content = "Here is code:\n```python\ndef foo():\n    pass\n```"
        assert detect_strategy(content) == ChunkStrategy.CODE_PYTHON

    def test_detects_python_def_start(self):
        content = "def calculate(x):\n    return x * 2"
        assert detect_strategy(content) == ChunkStrategy.CODE_PYTHON

    def test_detects_class_start(self):
        content = "class MyClass:\n    pass"
        assert detect_strategy(content) == ChunkStrategy.CODE_PYTHON

    def test_detects_markdown_multiple_headers(self):
        content = "# Title\n## Section 1\n## Section 2\n## Section 3"
        assert detect_strategy(content) == ChunkStrategy.CODE_MARKDOWN

    def test_defaults_to_recursive_for_prose(self):
        content = "This is a normal paragraph of text with no special structure."
        assert detect_strategy(content) == ChunkStrategy.RECURSIVE

    def test_single_markdown_header_falls_back_to_recursive(self):
        # 只有 1 个 ## 不触发 Markdown 策略
        content = "Some text\n## One Header\nMore text"
        assert detect_strategy(content) == ChunkStrategy.RECURSIVE
