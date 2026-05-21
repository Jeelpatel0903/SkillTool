import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class GoParser(BaseParser):
    _IMPORT_RE = re.compile(r'"([\w./\-]+)"')
    _FUNC_RE = re.compile(r"^func\s+(?:\([^)]+\)\s+)?(\w+)\s*\(", re.MULTILINE)
    _TYPE_STRUCT_RE = re.compile(r"^type\s+(\w+)\s+struct\s*\{", re.MULTILINE)
    _TYPE_INTERFACE_RE = re.compile(r"^type\s+(\w+)\s+interface\s*\{", re.MULTILINE)
    _PACKAGE_RE = re.compile(r"^package\s+(\w+)", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = list(dict.fromkeys(self._IMPORT_RE.findall(source)))[:15]
        chunks: List[CodeChunk] = []

        self._extract_types(lines, file_path, imports, chunks, "class", self._TYPE_STRUCT_RE, source)
        self._extract_types(lines, file_path, imports, chunks, "interface", self._TYPE_INTERFACE_RE, source)
        self._extract_funcs(lines, file_path, imports, chunks)

        if not chunks:
            pkg_m = self._PACKAGE_RE.search(source)
            name = pkg_m.group(1) if pkg_m else file_path.stem
            chunks.append(CodeChunk(
                file=str(file_path), language="go", type="module",
                name=name, content=source,
                start_line=1, end_line=len(lines),
                dependencies=imports,
            ))
        return chunks

    def _extract_types(self, lines, file_path, imports, chunks, chunk_type, pattern, source):
        for m in pattern.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="go",
                type=chunk_type, name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports[:5],
            ))

    def _extract_funcs(self, lines, file_path, imports, chunks):
        for m in self._FUNC_RE.finditer("\n".join(lines)):
            line_no = "\n".join(lines[:]).count("\n", 0, m.start())
            # Recalculate using source
            pass
        source = "\n".join(lines)
        for m in self._FUNC_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="go",
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports[:5],
            ))

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 500, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 80, len(lines))
