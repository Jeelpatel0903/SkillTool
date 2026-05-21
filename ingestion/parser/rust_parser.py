import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class RustParser(BaseParser):
    _USE_RE = re.compile(r"^use\s+([\w::{},\s*]+);", re.MULTILINE)
    _FN_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)\s*[<(]", re.MULTILINE)
    _STRUCT_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?struct\s+(\w+)", re.MULTILINE)
    _ENUM_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?enum\s+(\w+)", re.MULTILINE)
    _TRAIT_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?trait\s+(\w+)", re.MULTILINE)
    _IMPL_RE = re.compile(r"^impl(?:<[^>]+>)?\s+(?:\w+\s+for\s+)?(\w+)", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._USE_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []

        for pattern, chunk_type in [
            (self._STRUCT_RE, "class"),
            (self._ENUM_RE, "class"),
            (self._TRAIT_RE, "interface"),
            (self._IMPL_RE, "class"),
            (self._FN_RE, "function"),
        ]:
            for m in pattern.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="rust",
                    type=chunk_type, name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="rust", type="module",
                name=file_path.stem, content=source,
                start_line=1, end_line=len(lines),
                dependencies=imports,
            ))
        return chunks

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 500, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 80, len(lines))
