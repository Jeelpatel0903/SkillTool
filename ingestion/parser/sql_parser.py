import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class SqlParser(BaseParser):
    _TABLE_RE = re.compile(
        r"CREATE\s+(?:TABLE|TEMP\s+TABLE|TEMPORARY\s+TABLE)\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)\s*\(",
        re.IGNORECASE,
    )
    _VIEW_RE = re.compile(
        r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+(\w+)\s+AS", re.IGNORECASE
    )
    _PROC_RE = re.compile(
        r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:PROCEDURE|FUNCTION)\s+(\w+)\s*\(",
        re.IGNORECASE,
    )
    _INDEX_RE = re.compile(
        r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(\w+)\s+ON\s+(\w+)", re.IGNORECASE
    )
    _ALTER_RE = re.compile(r"ALTER\s+TABLE\s+(\w+)\s+(.+?)(?:;|$)", re.IGNORECASE | re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        chunks: List[CodeChunk] = []

        # Tables
        for m in self._TABLE_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_statement_end(lines, line_no)
            columns = self._extract_columns("\n".join(lines[line_no:end]))
            chunks.append(CodeChunk(
                file=str(file_path), language="sql",
                type="class", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=[],
                docstring=f"Columns: {', '.join(columns[:10])}",
            ))

        # Views
        for m in self._VIEW_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_statement_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="sql",
                type="module", name=f"view_{name}",
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=[],
            ))

        # Stored procedures / functions
        for m in self._PROC_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_statement_end(lines, line_no, look_for_end=True)
            chunks.append(CodeChunk(
                file=str(file_path), language="sql",
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=[],
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="sql", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=[],
            ))
        return chunks

    def _extract_columns(self, block: str) -> List[str]:
        inner = re.search(r"\((.*)\)", block, re.DOTALL)
        if not inner:
            return []
        cols = []
        for line in inner.group(1).splitlines():
            line = line.strip().rstrip(",")
            if line and not line.upper().startswith(("PRIMARY", "FOREIGN", "UNIQUE", "INDEX", "KEY", "CONSTRAINT", "--")):
                col = re.match(r"(\w+)", line)
                if col:
                    cols.append(col.group(1))
        return cols

    def _find_statement_end(self, lines, start: int, look_for_end: bool = False) -> int:
        for j in range(start, min(start + 200, len(lines))):
            if look_for_end and re.search(r"\bEND\b", lines[j], re.I):
                return j + 1
            if ";" in lines[j] and j > start:
                return j + 1
        return min(start + 50, len(lines))
