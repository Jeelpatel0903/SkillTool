import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .typescript_parser import TypeScriptParser


class ReactParser(TypeScriptParser):
    _HOOK_RE = re.compile(r"\b(use[A-Z]\w+)\s*\(", re.MULTILINE)
    _FC_RE = re.compile(
        r"(?:export\s+)?(?:const|function)\s+([A-Z][A-Za-z0-9]+)\s*"
        r"(?::\s*(?:React\.)?FC[^=]*)?\s*[=(]"
    )
    _MEMO_RE = re.compile(r"(?:export\s+)?const\s+([A-Z][A-Za-z0-9]+)\s*=\s*(?:React\.)?memo\s*\(")
    _CONTEXT_RE = re.compile(r"(?:const|export)\s+(\w+)\s*=\s*(?:React\.)?createContext\s*\(")
    _HOOK_DEF_RE = re.compile(r"(?:export\s+)?(?:function|const)\s+(use[A-Z]\w+)\s*[=(]")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        chunks = super().parse(file_path)
        lines = source.splitlines()

        # Detect hooks used
        hooks_used = list(dict.fromkeys(self._HOOK_RE.findall(source)))[:10]

        # Custom hook definitions
        for m in self._HOOK_DEF_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="react",
                type="function", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=hooks_used,
                docstring=f"Custom React hook",
            ))

        # React.memo wrapped components
        for m in self._MEMO_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="react",
                type="component", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=hooks_used,
                docstring="Memoized React component",
            ))

        # Context providers
        for m in self._CONTEXT_RE.finditer(source):
            line_no = source[:m.start()].count("\n")
            name = m.group(1)
            chunks.append(CodeChunk(
                file=str(file_path), language="react",
                type="module", name=name,
                content=lines[line_no] if line_no < len(lines) else "",
                start_line=line_no + 1, end_line=line_no + 2,
                dependencies=[],
                docstring="React context",
            ))

        # Relabel typescript chunks that look like React components
        for chunk in chunks:
            if chunk.language in ("typescript", "javascript") and chunk.type in ("function", "class"):
                if chunk.name and chunk.name[0].isupper() and "return" in chunk.content:
                    if re.search(r"<[A-Z][A-Za-z]+|<div|<span|<section|JSX", chunk.content):
                        chunk.language = "react"
                        chunk.type = "component"
                        chunk.docstring = (chunk.docstring or "") + f" Hooks: {', '.join(hooks_used[:5])}"

        return chunks
