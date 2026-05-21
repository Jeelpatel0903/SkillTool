import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class RubyParser(BaseParser):
    _REQUIRE_RE = re.compile(r"^require(?:_relative)?\s+['\"]([^'\"]+)['\"]", re.MULTILINE)
    _CLASS_RE = re.compile(r"^class\s+(\w+)(?:\s*<\s*[\w:]+)?\s*$", re.MULTILINE)
    _MODULE_RE = re.compile(r"^module\s+([\w:]+)\s*$", re.MULTILINE)
    _METHOD_RE = re.compile(r"^\s+def\s+(self\.)?(\w+)", re.MULTILINE)
    _ATTR_RE = re.compile(r"attr_(?:accessor|reader|writer)\s+((?::\w+(?:,\s*)?)+)")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._REQUIRE_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []

        # Classes
        for m in self._CLASS_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_end_block(lines, line_no)
            attrs = self._ATTR_RE.findall("\n".join(lines[line_no:end]))
            chunks.append(CodeChunk(
                file=str(file_path), language="ruby",
                type="class", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
                docstring=f"Attrs: {', '.join(a.strip() for a in attrs[:5])}" if attrs else "",
            ))

        # Modules
        for m in self._MODULE_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_end_block(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="ruby",
                type="module", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="ruby", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=imports,
            ))
        return chunks

    def _find_end_block(self, lines, start: int) -> int:
        depth = 0
        keywords_open = re.compile(r"\b(class|module|def|do|begin|if|unless|case|while|until|for)\b")
        keywords_close = re.compile(r"\bend\b")
        for j in range(start, min(start + 500, len(lines))):
            line = lines[j]
            depth += len(keywords_open.findall(line))
            depth -= len(keywords_close.findall(line))
            if j > start and depth <= 0:
                return j + 1
        return min(start + 80, len(lines))
