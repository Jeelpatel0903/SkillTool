import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .typescript_parser import TypeScriptParser


class JavaScriptParser(TypeScriptParser):
    _REQUIRE_RE = re.compile(
        r"(?:const|let|var)\s+(?:\{[^}]+\}|\w+)\s*=\s*require\s*\(['\"]([^'\"]+)['\"]\)"
    )
    _EXPORTS_NAMED_RE = re.compile(r"exports\.(\w+)\s*=")
    _MODULE_EXPORTS_RE = re.compile(r"module\.exports\s*=")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        cjs_imports = self._REQUIRE_RE.findall(source)
        chunks = super().parse(file_path)
        for chunk in chunks:
            chunk.dependencies = list(dict.fromkeys(chunk.dependencies + cjs_imports))[:10]
        return chunks
