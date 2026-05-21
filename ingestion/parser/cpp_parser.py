import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class CppParser(BaseParser):
    _INCLUDE_RE = re.compile(r'^#include\s+[<"]([^>"]+)[>"]', re.MULTILINE)
    _CLASS_RE = re.compile(
        r"^(?:template\s*<[^>]*>\s*)?"
        r"(?:class|struct)\s+(\w+)(?:\s*:\s*(?:public|private|protected)\s+[\w:]+)?\s*\{",
        re.MULTILINE,
    )
    _NAMESPACE_RE = re.compile(r"^namespace\s+(\w+)\s*\{", re.MULTILINE)
    _FUNC_RE = re.compile(
        r"^(?:(?:virtual|static|inline|explicit|constexpr|override|final)\s+)*"
        r"(?:[\w:*&<>]+\s+)+(\w+)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?"
        r"(?:override\s*)?(?:final\s*)?\{",
        re.MULTILINE,
    )
    _ENUM_RE = re.compile(r"^enum\s+(?:class\s+)?(\w+)\s*\{", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        includes = self._INCLUDE_RE.findall(source)[:15]
        lang = "cpp" if file_path.suffix.lower() in (".cpp", ".cc", ".cxx", ".c++") else "c"
        chunks: List[CodeChunk] = []

        for pattern, chunk_type in [
            (self._CLASS_RE, "class"),
            (self._ENUM_RE, "class"),
        ]:
            for m in pattern.finditer(source):
                line_no = source[:m.start()].count("\n")
                name = m.group(1)
                end = self._find_block_end(lines, line_no)
                chunks.append(CodeChunk(
                    file=str(file_path), language=lang,
                    type=chunk_type, name=name,
                    content="\n".join(lines[line_no:end]),
                    start_line=line_no + 1, end_line=end,
                    dependencies=includes,
                ))

        for m in self._FUNC_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            if name in ("if", "while", "for", "switch", "catch"):
                continue
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=includes,
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language=lang, type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=includes,
            ))
        return chunks

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 800, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 150, len(lines))
