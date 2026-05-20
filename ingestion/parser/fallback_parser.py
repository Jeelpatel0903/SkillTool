from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser

_LANG_MAP = {
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".txt": "text",
}

_CHUNK_LINES = 80
_OVERLAP_LINES = 15


class FallbackParser(BaseParser):
    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []

        language = _LANG_MAP.get(file_path.suffix.lower(), "text")
        lines = source.splitlines()

        if len(lines) <= _CHUNK_LINES:
            return [CodeChunk(
                file=str(file_path),
                language=language,
                type="module",
                name=file_path.stem,
                content=source,
                start_line=1,
                end_line=len(lines),
            )]

        chunks = []
        step = _CHUNK_LINES - _OVERLAP_LINES
        i = 0
        chunk_num = 1
        while i < len(lines):
            end = min(i + _CHUNK_LINES, len(lines))
            content = "\n".join(lines[i:end])
            chunks.append(CodeChunk(
                file=str(file_path),
                language=language,
                type="block",
                name=f"{file_path.stem}_chunk{chunk_num}",
                content=content,
                start_line=i + 1,
                end_line=end,
            ))
            i += step
            chunk_num += 1
        return chunks
