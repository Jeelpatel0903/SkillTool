import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class KotlinParser(BaseParser):
    _IMPORT_RE = re.compile(r"^import\s+([\w.]+)(?:\.\*)?", re.MULTILINE)
    _CLASS_RE = re.compile(
        r"(?:data\s+|sealed\s+|abstract\s+|open\s+|inner\s+)?class\s+(\w+)"
        r"(?:<[^>]+>)?(?:\s*\([^)]*\))?(?:\s*:\s*[\w<>, ()]+)?\s*\{"
    )
    _OBJECT_RE = re.compile(r"(?:companion\s+)?object\s+(\w+)?\s*(?::\s*[\w<>]+)?\s*\{")
    _INTERFACE_RE = re.compile(r"(?:fun\s+)?interface\s+(\w+)(?:<[^>]+>)?\s*\{")
    _FUN_RE = re.compile(
        r"(?:suspend\s+)?(?:inline\s+)?(?:override\s+)?(?:operator\s+)?"
        r"(?:fun)\s+(?:<[^>]+>\s+)?(\w+)\s*\("
    )
    _ANNOTATION_RE = re.compile(r"@(\w+)\s*(?:\([^)]*\))?\s*\n", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._IMPORT_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []

        for pattern, chunk_type in [
            (self._INTERFACE_RE, "interface"),
            (self._CLASS_RE, "class"),
            (self._OBJECT_RE, "class"),
        ]:
            for m in pattern.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1) or "AnonymousObject"
                end = self._find_block_end(lines, line_no)
                annotations = self._ANNOTATION_RE.findall("\n".join(lines[max(0, line_no-3):line_no]))
                chunks.append(CodeChunk(
                    file=str(file_path), language="kotlin",
                    type=chunk_type, name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                    docstring=f"Annotations: @{', @'.join(annotations)}" if annotations else "",
                ))

        if not chunks:
            for m in self._FUN_RE.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language="kotlin",
                    type="function", name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=imports,
                ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="kotlin", type="module",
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
