import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class SwiftParser(BaseParser):
    _IMPORT_RE = re.compile(r"^import\s+(\w+)", re.MULTILINE)
    _CLASS_RE = re.compile(
        r"(?:public\s+|private\s+|internal\s+|open\s+|final\s+)*"
        r"(?:class|struct|actor)\s+(\w+)"
        r"(?:<[^>]+>)?(?:\s*:\s*[\w,\s<>]+)?\s*\{"
    )
    _PROTOCOL_RE = re.compile(
        r"(?:public\s+|private\s+|internal\s+)?protocol\s+(\w+)"
        r"(?:\s*:\s*[\w,\s]+)?\s*\{"
    )
    _ENUM_RE = re.compile(
        r"(?:public\s+|private\s+|internal\s+)?(?:indirect\s+)?enum\s+(\w+)"
        r"(?:<[^>]+>)?(?:\s*:\s*[\w,\s]+)?\s*\{"
    )
    _EXTENSION_RE = re.compile(r"extension\s+(\w+)(?:\s*:\s*[\w,\s]+)?\s*\{")
    _FUNC_RE = re.compile(
        r"(?:(?:public|private|internal|open|override|static|class|final|async|throws)\s+)*"
        r"func\s+(\w+)\s*(?:<[^>]+>)?\s*\("
    )

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._IMPORT_RE.findall(source)[:10]
        chunks: List[CodeChunk] = []

        for pattern, chunk_type in [
            (self._PROTOCOL_RE, "interface"),
            (self._CLASS_RE, "class"),
            (self._ENUM_RE, "class"),
            (self._EXTENSION_RE, "class"),
        ]:
            for m in pattern.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="swift",
                    type=chunk_type, name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                ))

        if not chunks:
            for m in self._FUNC_RE.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="swift",
                    type="function", name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="swift", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=imports,
            ))
        return chunks

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 600, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 100, len(lines))
