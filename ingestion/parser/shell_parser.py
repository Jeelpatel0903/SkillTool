import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class ShellParser(BaseParser):
    _FUNC_RE = re.compile(
        r"^(?:function\s+)?(\w+)\s*\(\s*\)\s*\{", re.MULTILINE
    )
    _EXPORT_RE = re.compile(r"^export\s+(\w+)(?:=(.+))?$", re.MULTILINE)
    _ALIAS_RE = re.compile(r"^alias\s+(\w+)=", re.MULTILINE)
    _SOURCE_RE = re.compile(r"^(?:\.|source)\s+(.+)$", re.MULTILINE)
    _SHEBANG_RE = re.compile(r"^#!\s*(.+)$")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        sources = self._SOURCE_RE.findall(source)[:10]
        chunks: List[CodeChunk] = []

        shebang_m = self._SHEBANG_RE.match(source)
        interpreter = shebang_m.group(1).strip() if shebang_m else "sh"

        # Functions
        for m in self._FUNC_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_func_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="shell",
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=sources,
                docstring=f"Shell function ({interpreter})",
            ))

        # Exports as a group
        exports = self._EXPORT_RE.findall(source)
        if exports:
            export_content = "\n".join(
                f"export {name}={val.strip()}" for name, val in exports[:20]
            )
            chunks.append(CodeChunk(
                file=str(file_path), language="shell",
                type="module", name=f"{file_path.stem}_exports",
                content=export_content,
                start_line=1, end_line=len(lines),
                dependencies=[],
                docstring=f"Shell exports: {', '.join(n for n, _ in exports[:10])}",
            ))

        # Aliases
        aliases = self._ALIAS_RE.findall(source)
        if aliases:
            chunks.append(CodeChunk(
                file=str(file_path), language="shell",
                type="module", name=f"{file_path.stem}_aliases",
                content="\n".join(f"alias {a}=..." for a in aliases[:20]),
                start_line=1, end_line=len(lines),
                dependencies=[],
                docstring=f"Shell aliases: {', '.join(aliases[:10])}",
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="shell", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=sources,
                docstring=f"Shell script ({interpreter})",
            ))
        return chunks

    def _find_func_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 300, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 50, len(lines))
