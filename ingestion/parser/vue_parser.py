import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class VueParser(BaseParser):
    _SCRIPT_RE = re.compile(r"<script(?:\s+setup)?[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)
    _TEMPLATE_RE = re.compile(r"<template>(.*?)</template>", re.DOTALL | re.IGNORECASE)
    _STYLE_RE = re.compile(r"<style(?:[^>]*)>(.*?)</style>", re.DOTALL | re.IGNORECASE)
    _IMPORT_RE = re.compile(r"^import\s+.+from\s+['\"]([^'\"]+)['\"]", re.MULTILINE)
    _COMPONENT_NAME_RE = re.compile(r"name\s*:\s*['\"]([^'\"]+)['\"]")
    _DEFINE_COMPONENT_RE = re.compile(r"defineComponent\s*\(")
    _DEFINE_PROPS_RE = re.compile(r"defineProps\s*[(<]")
    _DEFINE_EMITS_RE = re.compile(r"defineEmits\s*\(")

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        chunks: List[CodeChunk] = []

        script_m = self._SCRIPT_RE.search(source)
        template_m = self._TEMPLATE_RE.search(source)
        style_m = self._STYLE_RE.search(source)

        script_content = script_m.group(1).strip() if script_m else ""
        imports = self._IMPORT_RE.findall(script_content)

        # Component name detection
        name_m = self._COMPONENT_NAME_RE.search(script_content) if script_content else None
        component_name = name_m.group(1) if name_m else file_path.stem

        # Script block as component
        if script_content:
            start_line = source[:script_m.start()].count("\n") + 1 if script_m else 1
            end_line = source[:script_m.end()].count("\n") + 1 if script_m else len(lines)
            is_setup = bool(re.search(r"<script\s+setup", source, re.I))
            features = []
            if self._DEFINE_PROPS_RE.search(script_content):
                features.append("defineProps")
            if self._DEFINE_EMITS_RE.search(script_content):
                features.append("defineEmits")
            chunks.append(CodeChunk(
                file=str(file_path), language="vue",
                type="component", name=component_name,
                content=script_content[:3000],
                start_line=start_line, end_line=end_line,
                dependencies=imports[:10],
                docstring=f"Vue{'3 Composition' if is_setup else ' Options'} API component. Features: {', '.join(features) or 'none'}",
            ))

        # Template block
        if template_m:
            template_content = template_m.group(1).strip()
            start_line = source[:template_m.start()].count("\n") + 1
            end_line = source[:template_m.end()].count("\n") + 1
            chunks.append(CodeChunk(
                file=str(file_path), language="vue",
                type="module", name=f"{component_name}_template",
                content=template_content[:2000],
                start_line=start_line, end_line=end_line,
                dependencies=[],
            ))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language="vue", type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=imports[:10],
            ))
        return chunks
