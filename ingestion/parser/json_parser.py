import json
import re
from pathlib import Path
from typing import Any, Dict, List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class JsonParser(BaseParser):
    _OPENAPI_PATHS_RE = re.compile(r'"paths"\s*:\s*\{')
    _NPM_KEYS = {"name", "version", "scripts", "dependencies", "devDependencies", "peerDependencies"}
    _TSCONFIG_KEYS = {"compilerOptions", "include", "exclude", "extends"}

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        suffix = file_path.suffix.lower()
        lang = "json" if suffix == ".json" else "toml" if suffix == ".toml" else "yaml"

        chunks: List[CodeChunk] = []

        if suffix == ".json":
            chunks.extend(self._parse_json(file_path, source, lines, lang))
        else:
            # TOML/YAML — treat as module
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name=file_path.stem,
                content=source[:3000],
                start_line=1, end_line=len(lines),
                dependencies=[],
            ))

        return chunks or [CodeChunk(
            file=str(file_path), language=lang, type="module",
            name=file_path.stem, content=source[:2000],
            start_line=1, end_line=len(lines), dependencies=[],
        )]

    def _parse_json(self, file_path: Path, source: str, lines: list, lang: str) -> List[CodeChunk]:
        chunks: List[CodeChunk] = []
        try:
            data = json.loads(source)
        except json.JSONDecodeError:
            return [CodeChunk(
                file=str(file_path), language=lang, type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=[],
            )]

        fname = file_path.name.lower()

        # package.json
        if fname == "package.json" and isinstance(data, dict):
            deps = (
                list(data.get("dependencies", {}).keys())
                + list(data.get("devDependencies", {}).keys())
            )[:20]
            scripts = list(data.get("scripts", {}).keys())
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name="package_config",
                content=f"Package: {data.get('name','')}\nVersion: {data.get('version','')}\n"
                        f"Scripts: {', '.join(scripts)}\nDependencies: {', '.join(deps[:10])}",
                start_line=1, end_line=len(lines),
                dependencies=deps[:10],
            ))
            return chunks

        # tsconfig / jsconfig
        if fname in ("tsconfig.json", "jsconfig.json") and isinstance(data, dict):
            opts = data.get("compilerOptions", {})
            summary = "\n".join(f"{k}: {v}" for k, v in list(opts.items())[:20])
            chunks.append(CodeChunk(
                file=str(file_path), language=lang,
                type="module", name="tsconfig",
                content=f"TypeScript Config:\n{summary}",
                start_line=1, end_line=len(lines), dependencies=[],
            ))
            return chunks

        # OpenAPI / Swagger
        if isinstance(data, dict) and ("paths" in data or "openapi" in data or "swagger" in data):
            paths = data.get("paths", {})
            for path, methods in list(paths.items())[:30]:
                for method, spec in (methods or {}).items():
                    if isinstance(spec, dict):
                        name = spec.get("operationId", f"{method}_{path.replace('/', '_')}")
                        summary = spec.get("summary", "")
                        chunks.append(CodeChunk(
                            file=str(file_path), language=lang,
                            type="function", name=name,
                            content=f"{method.upper()} {path}\n{summary}\n{json.dumps(spec, indent=2)[:500]}",
                            start_line=1, end_line=len(lines), dependencies=[],
                        ))
            return chunks

        # Generic JSON — top-level keys as chunks
        if isinstance(data, dict):
            for key, value in list(data.items())[:20]:
                val_str = json.dumps(value, indent=2) if not isinstance(value, str) else value
                chunks.append(CodeChunk(
                    file=str(file_path), language=lang,
                    type="module", name=key,
                    content=f"{key}:\n{val_str[:500]}",
                    start_line=1, end_line=len(lines), dependencies=[],
                ))

        return chunks
