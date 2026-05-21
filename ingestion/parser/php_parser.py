import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class PhpParser(BaseParser):
    _NAMESPACE_RE = re.compile(r"^namespace\s+([\w\\]+);", re.MULTILINE)
    _USE_RE = re.compile(r"^use\s+([\w\\]+)(?:\s+as\s+\w+)?;", re.MULTILINE)
    _CLASS_RE = re.compile(
        r"(?:abstract\s+|final\s+)?class\s+(\w+)(?:\s+extends\s+\w+)?(?:\s+implements\s+[\w,\s]+)?\s*\{"
    )
    _INTERFACE_RE = re.compile(r"interface\s+(\w+)(?:\s+extends\s+[\w,\s]+)?\s*\{")
    _TRAIT_RE = re.compile(r"trait\s+(\w+)\s*\{")
    _FUNC_RE = re.compile(
        r"(?:public|private|protected|static)?\s*function\s+(\w+)\s*\([^)]*\)\s*(?::\s*\??\w+)?\s*\{"
    )

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        ns = self._NAMESPACE_RE.findall(source)
        imports = self._USE_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []

        for pattern, chunk_type in [
            (self._CLASS_RE, "class"),
            (self._INTERFACE_RE, "interface"),
            (self._TRAIT_RE, "class"),
        ]:
            for m in pattern.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="php",
                    type=chunk_type, name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                    docstring=f"Namespace: {ns[0]}" if ns else "",
                ))

        if not chunks:
            for m in self._FUNC_RE.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="php",
                    type="function", name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="php", type="module",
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
