import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class CSharpParser(BaseParser):
    # Patterns for C# constructs
    _CLASS_RE = re.compile(
        r"(?:public|internal|private|protected)?\s*(?:abstract|sealed|static|partial)?\s*"
        r"(?:class|interface|struct|record|enum)\s+(\w+)"
    )
    _METHOD_RE = re.compile(
        r"(?:public|private|protected|internal|static|virtual|override|async)[\s\w<>\[\],?]+\s+(\w+)\s*\("
    )
    _USING_RE = re.compile(r"^using\s+([\w.]+);", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []

        lines = source.splitlines()
        chunks: List[CodeChunk] = []

        usings = self._USING_RE.findall(source)
        class_blocks = self._extract_blocks(lines, self._CLASS_RE)

        if class_blocks:
            for name, start, end, block_type in class_blocks:
                content = "\n".join(lines[start:end])
                is_interface = block_type == "interface"
                chunks.append(CodeChunk(
                    file=str(file_path),
                    language="csharp",
                    type="interface" if is_interface else "class",
                    name=name,
                    content=content,
                    start_line=start + 1,
                    end_line=end,
                    dependencies=usings[:10],
                ))
        else:
            chunks.append(CodeChunk(
                file=str(file_path),
                language="csharp",
                type="module",
                name=file_path.stem,
                content=source,
                start_line=1,
                end_line=len(lines),
                dependencies=usings[:10],
            ))

        return chunks

    def _extract_blocks(self, lines: list, pattern: re.Pattern) -> list:
        blocks = []
        for i, line in enumerate(lines):
            m = pattern.search(line)
            if m:
                name = m.group(1)
                block_type = "interface" if "interface" in line else "class"
                start = i
                depth = 0
                end = i
                for j in range(i, min(i + 500, len(lines))):
                    depth += lines[j].count("{") - lines[j].count("}")
                    if depth > 0 or (j == i and "{" not in lines[j]):
                        end = j
                        if depth <= 0 and j > i:
                            break
                blocks.append((name, start, end + 1, block_type))
        return blocks
