import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class TypeScriptParser(BaseParser):
    _IMPORT_RE = re.compile(r"^import\s+.+from\s+['\"](.+)['\"]", re.MULTILINE)
    _FUNC_RE = re.compile(
        r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+(\w+)\s*[(<]"
    )
    _ARROW_RE = re.compile(
        r"(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*(?::\s*\S+\s*)?=>"
    )
    _CLASS_RE = re.compile(r"(?:export\s+)?(?:abstract\s+)?class\s+(\w+)")
    _INTERFACE_RE = re.compile(r"(?:export\s+)?interface\s+(\w+)")
    _TYPE_RE = re.compile(r"(?:export\s+)?type\s+(\w+)\s*=")
    _COMPONENT_RE = re.compile(
        r"(?:export\s+)?(?:default\s+)?(?:const|function)\s+([A-Z]\w+)"
    )

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []

        lines = source.splitlines()
        imports = self._IMPORT_RE.findall(source)
        is_tsx = file_path.suffix in (".tsx", ".jsx")
        language = "typescript" if file_path.suffix in (".ts", ".tsx") else "javascript"

        chunks: List[CodeChunk] = []

        # Extract named blocks
        self._extract_functions(lines, file_path, language, imports, chunks)
        self._extract_classes(lines, file_path, language, imports, chunks, is_tsx)
        self._extract_interfaces(lines, file_path, language, imports, chunks)

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path),
                language=language,
                type="module",
                name=file_path.stem,
                content=source,
                start_line=1,
                end_line=len(lines),
                dependencies=imports[:10],
            ))
        return chunks

    def _extract_functions(self, lines, file_path, language, imports, chunks):
        for i, line in enumerate(lines):
            m = self._FUNC_RE.search(line) or self._ARROW_RE.search(line)
            if not m:
                continue
            name = m.group(1)
            end = self._find_block_end(lines, i)
            chunks.append(CodeChunk(
                file=str(file_path),
                language=language,
                type="function",
                name=name,
                content="\n".join(lines[i:end]),
                start_line=i + 1,
                end_line=end,
                dependencies=imports[:5],
            ))

    def _extract_classes(self, lines, file_path, language, imports, chunks, is_tsx):
        for i, line in enumerate(lines):
            m = self._CLASS_RE.search(line)
            if not m:
                continue
            name = m.group(1)
            chunk_type = "component" if is_tsx and name[0].isupper() else "class"
            end = self._find_block_end(lines, i)
            chunks.append(CodeChunk(
                file=str(file_path),
                language=language,
                type=chunk_type,
                name=name,
                content="\n".join(lines[i:end]),
                start_line=i + 1,
                end_line=end,
                dependencies=imports[:5],
            ))

    def _extract_interfaces(self, lines, file_path, language, imports, chunks):
        for i, line in enumerate(lines):
            m = self._INTERFACE_RE.search(line) or self._TYPE_RE.search(line)
            if not m:
                continue
            name = m.group(1)
            end = self._find_block_end(lines, i, default_span=10)
            chunks.append(CodeChunk(
                file=str(file_path),
                language=language,
                type="interface",
                name=name,
                content="\n".join(lines[i:end]),
                start_line=i + 1,
                end_line=end,
                dependencies=[],
            ))

    def _find_block_end(self, lines, start, default_span=50) -> int:
        depth = 0
        for j in range(start, min(start + 300, len(lines))):
            depth += lines[j].count("{") - lines[j].count("}")
            if depth > 0 and j > start and depth <= 0:
                return j + 1
            if depth <= 0 and j > start + 1:
                return j + 1
        return min(start + default_span, len(lines))
