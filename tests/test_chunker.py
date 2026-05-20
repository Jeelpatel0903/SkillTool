"""Tests for the chunker."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ingestion.models import CodeChunk
from ingestion.chunker import split_chunk, chunk_file_output


def _make_chunk(content: str, name: str = "test_func") -> CodeChunk:
    lines = content.splitlines()
    return CodeChunk(
        file="test.py",
        language="python",
        type="function",
        name=name,
        content=content,
        start_line=1,
        end_line=len(lines),
    )


class TestChunker:
    def test_small_chunk_unchanged(self):
        chunk = _make_chunk("def hello():\n    pass")
        result = split_chunk(chunk, max_tokens=100)
        assert len(result) == 1
        assert result[0].name == "test_func"

    def test_large_chunk_split(self):
        # Create chunk with many lines that will exceed token budget
        content = "\n".join([f"    line_{i} = {i}" for i in range(500)])
        chunk = _make_chunk(f"def big_function():\n{content}")
        result = split_chunk(chunk, max_tokens=200)
        assert len(result) > 1

    def test_split_chunks_cover_all_lines(self):
        lines = [f"line_{i}" for i in range(200)]
        chunk = _make_chunk("\n".join(lines))
        parts = split_chunk(chunk, max_tokens=100)
        # all parts together should cover the content
        all_content = " ".join(p.content for p in parts)
        for i in [0, 50, 150]:
            assert f"line_{i}" in all_content

    def test_chunk_file_output_passthrough(self):
        chunks = [_make_chunk("short content", f"func_{i}") for i in range(5)]
        result = chunk_file_output(chunks, max_tokens=500)
        assert len(result) == 5
