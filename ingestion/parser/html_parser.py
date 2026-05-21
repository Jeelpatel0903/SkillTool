import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class HtmlParser(BaseParser):
    _SCRIPT_RE = re.compile(r"<script(?:[^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
    _STYLE_RE = re.compile(r"<style(?:[^>]*)>(.*?)</style>", re.DOTALL | re.IGNORECASE)
    _COMPONENT_RE = re.compile(r"<([A-Z][A-Za-z0-9]+)[\s/>]")
    _ID_RE = re.compile(r'\bid=["\']([^"\']+)["\']')
    _TEMPLATE_ATTR_RE = re.compile(r'\*ngFor|\*ngIf|v-for|v-if|:class|@click|\[ngModel\]', re.I)
    _LINK_RE = re.compile(r'<link[^>]+href=["\']([^"\']+)["\']', re.I)
    _SCRIPT_SRC_RE = re.compile(r'<script[^>]+src=["\']([^"\']+)["\']', re.I)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        chunks: List[CodeChunk] = []

        # Detect framework
        framework = self._detect_framework(source)
        lang = f"html-{framework}" if framework else "html"

        # Extract inline scripts
        for m in self._SCRIPT_RE.finditer(source):
            script_content = m.group(1).strip()
            if not script_content:
                continue
            start_line = source[:m.start()].count("\n") + 1
            end_line = source[:m.end()].count("\n") + 1
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="function", name=f"script_block_{start_line}",
                content=script_content,
                start_line=start_line, end_line=end_line,
                dependencies=self._SCRIPT_SRC_RE.findall(source)[:5],
            ))

        # Extract inline styles
        for m in self._STYLE_RE.finditer(source):
            style_content = m.group(1).strip()
            if not style_content:
                continue
            start_line = source[:m.start()].count("\n") + 1
            end_line = source[:m.end()].count("\n") + 1
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name=f"style_block_{start_line}",
                content=style_content,
                start_line=start_line, end_line=end_line,
                dependencies=[],
            ))

        # Full document as module chunk
        deps = (
            self._LINK_RE.findall(source)[:5]
            + self._SCRIPT_SRC_RE.findall(source)[:5]
        )
        chunks.append(CodeChunk(
            file=str(file_path), language=lang,
            type="module", name=file_path.stem,
            content=source[:3000],
            start_line=1, end_line=len(lines),
            dependencies=deps[:10],
        ))
        return chunks

    def _detect_framework(self, source: str) -> str:
        if re.search(r"\*ngFor|\*ngIf|\[ngModel\]|\(click\)|ng-", source):
            return "angular"
        if re.search(r"v-for|v-if|v-model|v-bind|:class|@click|<template>", source):
            return "vue"
        if re.search(r"data-react|__NEXT_DATA__|ReactDOM\.render", source):
            return "react"
        return ""
