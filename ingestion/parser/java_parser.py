import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class JavaParser(BaseParser):
    _IMPORT_RE = re.compile(r"^import\s+(?:static\s+)?([\w.]+)(?:\.\*)?;", re.MULTILINE)
    _CLASS_RE = re.compile(
        r"(?:^|\n)[ \t]*(?:@\w+(?:\([^)]*\))?[ \t]*\n[ \t]*)*"
        r"(?:public|private|protected|abstract|final|static)?"
        r"(?:\s+(?:public|private|protected|abstract|final|static))*\s+"
        r"(?:class|interface|enum|record|@interface)\s+(\w+)"
    )
    _METHOD_RE = re.compile(
        r"(?:public|private|protected|static|final|abstract|synchronized|default)"
        r"[\s\w<>\[\]?,@]+\s+(\w+)\s*\([^)]*\)\s*(?:throws\s+[\w,\s]+)?\s*\{"
    )
    _ANNOTATION_CLASS_RE = re.compile(
        r"@(?:Component|Service|Repository|Controller|RestController|Bean"
        r"|Configuration|Entity|Table|SpringBootApplication|NgModule"
        r"|Injectable|Directive)\b"
    )

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._IMPORT_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []
        self._extract_types(lines, file_path, imports, source, chunks)
        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="java", type="module",
                name=file_path.stem, content=source,
                start_line=1, end_line=len(lines),
                dependencies=imports,
            ))
        return chunks

    def _extract_types(self, lines, file_path, imports, source, chunks):
        class_re = re.compile(
            r"(?:public|private|protected|abstract|final|static)?"
            r"(?:\s+(?:public|private|protected|abstract|final|static))*\s+"
            r"(class|interface|enum|record|@interface)\s+(\w+)"
        )
        for i, line in enumerate(lines):
            m = class_re.search(line)
            if not m:
                continue
            block_type = "interface" if m.group(1) in ("interface", "@interface") else "class"
            name = m.group(2)
            end = self._find_block_end(lines, i)
            chunk_content = "\n".join(lines[i:end])
            chunks.append(CodeChunk(
                file=str(file_path), language="java",
                type=block_type, name=name,
                content=chunk_content,
                start_line=i + 1, end_line=end,
                dependencies=imports,
                docstring=self._extract_javadoc(lines, i),
            ))

    def _extract_javadoc(self, lines, class_line: int) -> str:
        for j in range(class_line - 1, max(0, class_line - 10), -1):
            if "/**" in lines[j]:
                doc_lines = []
                for k in range(j, class_line):
                    doc_lines.append(lines[k].strip().lstrip("*").strip())
                    if "*/" in lines[k]:
                        break
                return " ".join(l for l in doc_lines if l and not l.startswith("@"))[:300]
        return ""

    def _find_block_end(self, lines, start: int) -> int:
        depth = 0
        for j in range(start, min(start + 800, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if j > start and depth <= 0:
                return j + 1
        return min(start + 120, len(lines))
