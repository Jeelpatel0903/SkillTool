import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class CssParser(BaseParser):
    _SELECTOR_RE = re.compile(
        r"^((?:[.#:][\w\-]+|[\w\-]+(?::[\w\-]+)?|@[\w\-]+)"
        r"(?:\s*[,+~>]\s*(?:[.#:][\w\-]+|[\w\-]+))*)\s*\{",
        re.MULTILINE,
    )
    _VAR_RE = re.compile(r"^(--[\w\-]+)\s*:", re.MULTILINE)
    _MIXIN_RE = re.compile(r"^@mixin\s+([\w\-]+)", re.MULTILINE)
    _KEYFRAME_RE = re.compile(r"^@keyframes\s+([\w\-]+)", re.MULTILINE)
    _IMPORT_RE = re.compile(r"@import\s+['\"]([^'\"]+)['\"]")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        suffix = file_path.suffix.lower().lstrip(".")
        lang = {"css": "css", "scss": "scss", "sass": "scss", "less": "less"}.get(suffix, "css")
        imports = self._IMPORT_RE.findall(source)[:10]
        chunks: List[CodeChunk] = []

        # CSS variables as a group
        vars_found = self._VAR_RE.findall(source)
        if vars_found:
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name=f"{file_path.stem}_variables",
                content="\n".join(f"{v}: ..." for v in vars_found[:50]),
                start_line=1, end_line=len(lines),
                dependencies=[],
            ))

        # Mixins (SCSS/LESS)
        for m in self._MIXIN_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=[],
            ))

        # Keyframes
        for m in self._KEYFRAME_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name=f"keyframes_{name}",
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=[],
            ))

        # Full file module chunk
        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name=file_path.stem,
                content=source[:3000],
                start_line=1, end_line=len(lines),
                dependencies=imports,
            ))
        return chunks

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 200, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 40, len(lines))
