import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class SvelteParser(BaseParser):
    _SCRIPT_RE = re.compile(r"<script(?:[^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
    _STYLE_RE = re.compile(r"<style(?:[^>]*)>(.*?)</style>", re.DOTALL | re.IGNORECASE)
    _IMPORT_RE = re.compile(r"^import\s+.+from\s+['\"]([^'\"]+)['\"]", re.MULTILINE)
    _EXPORT_RE = re.compile(r"^export\s+let\s+(\w+)", re.MULTILINE)
    _STORE_RE = re.compile(r"(?:writable|readable|derived)\s*\(")
    _EVENT_RE = re.compile(r"on:(\w+)=")
    _REACTIVE_RE = re.compile(r"^\$:\s+", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        chunks: List[CodeChunk] = []

        script_m = self._SCRIPT_RE.search(source)
        script_content = script_m.group(1).strip() if script_m else ""
        imports = self._IMPORT_RE.findall(script_content)
        props = self._EXPORT_RE.findall(script_content)
        events = list(dict.fromkeys(self._EVENT_RE.findall(source)))
        has_stores = bool(self._STORE_RE.search(script_content))
        reactive_count = len(self._REACTIVE_RE.findall(script_content))

        if script_content:
            start_line = source[:script_m.start()].count("\n") + 1
            end_line = source[:script_m.end()].count("\n") + 1
            chunks.append(CodeChunk(
                file=str(file_path), language="svelte",
                type="component", name=file_path.stem,
                content=script_content[:3000],
                start_line=start_line, end_line=end_line,
                dependencies=imports[:10],
                docstring=(
                    f"Svelte component. Props: {', '.join(props[:5]) or 'none'}. "
                    f"Events: {', '.join(events[:5]) or 'none'}. "
                    f"Stores: {'yes' if has_stores else 'no'}. "
                    f"Reactive statements: {reactive_count}."
                ),
            ))

        # Template (rest of file minus script/style)
        template = re.sub(r"<script[^>]*>.*?</script>", "", source, flags=re.DOTALL | re.IGNORECASE)
        template = re.sub(r"<style[^>]*>.*?</style>", "", template, flags=re.DOTALL | re.IGNORECASE).strip()
        if template:
            chunks.append(CodeChunk(
                file=str(file_path), language="svelte",
                type="module", name=f"{file_path.stem}_template",
                content=template[:2000],
                start_line=1, end_line=len(lines),
                dependencies=[],
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="svelte", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=imports[:10],
            ))
        return chunks
