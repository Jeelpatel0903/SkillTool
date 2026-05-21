import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class YamlTomlParser(BaseParser):
    _YAML_KEY_RE = re.compile(r"^(\w[\w\-]*):\s*", re.MULTILINE)
    _GITHUB_JOB_RE = re.compile(r"^\s{2}(\w[\w\-]*):\s*$", re.MULTILINE)
    _DOCKER_SERVICE_RE = re.compile(r"^\s{2}(\w[\w\-]*):\s*$", re.MULTILINE)
    _TOML_SECTION_RE = re.compile(r"^\[([^\]]+)\]", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        suffix = file_path.suffix.lower()
        lang = "toml" if suffix == ".toml" else "yaml"
        fname = file_path.name.lower()
        chunks: List[CodeChunk] = []

        if lang == "toml":
            chunks.extend(self._parse_toml(file_path, source, lines))
        elif "github" in str(file_path) or fname in (".github",) or "workflows" in str(file_path):
            chunks.extend(self._parse_github_action(file_path, source, lines))
        elif fname in ("docker-compose.yml", "docker-compose.yaml",
                       "docker-compose.override.yml"):
            chunks.extend(self._parse_docker_compose(file_path, source, lines))
        elif fname in ("kubernetes.yml", "kubernetes.yaml") or "k8s" in fname:
            chunks.extend(self._parse_k8s(file_path, source, lines))
        else:
            chunks.extend(self._parse_generic_yaml(file_path, source, lines))

        if not chunks:
            chunks.append(CodeChunk(
                file=str(file_path), language=lang, type="module",
                name=file_path.stem, content=source[:3000],
                start_line=1, end_line=len(lines), dependencies=[],
            ))
        return chunks

    def _parse_toml(self, file_path, source, lines) -> List[CodeChunk]:
        chunks = []
        for m in self._TOML_SECTION_RE.finditer(source):
            name = m.group(1).replace(".", "_")
            line_no = source[:m.start()].count("\n")
            # Find next section or EOF
            next_m = self._TOML_SECTION_RE.search(source, m.end())
            end_line = source[:next_m.start()].count("\n") if next_m else len(lines)
            chunks.append(CodeChunk(
                file=str(file_path), language="toml",
                type="module", name=name,
                content="\n".join(lines[line_no:end_line]),
                start_line=line_no + 1, end_line=end_line,
                dependencies=[],
            ))
        return chunks

    def _parse_github_action(self, file_path, source, lines) -> List[CodeChunk]:
        chunks = []
        name_m = re.search(r"^name:\s*(.+)$", source, re.MULTILINE)
        wf_name = name_m.group(1).strip() if name_m else file_path.stem
        # Extract jobs
        jobs_section = re.search(r"^jobs:\s*\n(.*?)(?=^\w|\Z)", source, re.DOTALL | re.MULTILINE)
        if jobs_section:
            job_re = re.compile(r"^\s{2}(\w[\w\-]*):\s*$", re.MULTILINE)
            for jm in job_re.finditer(jobs_section.group(0)):
                job_name = jm.group(1)
                line_no = source[:jobs_section.start() + jm.start()].count("\n")
                chunks.append(CodeChunk(
                    file=str(file_path), language="yaml",
                    type="function", name=f"{wf_name}__{job_name}",
                    content="\n".join(lines[line_no:min(line_no + 40, len(lines))]),
                    start_line=line_no + 1, end_line=min(line_no + 40, len(lines)),
                    dependencies=[],
                    docstring=f"GitHub Actions workflow: {wf_name}, job: {job_name}",
                ))
        chunks.append(CodeChunk(
            file=str(file_path), language="yaml",
            type="module", name=wf_name,
            content=source[:3000],
            start_line=1, end_line=len(lines), dependencies=[],
            docstring="GitHub Actions workflow",
        ))
        return chunks

    def _parse_docker_compose(self, file_path, source, lines) -> List[CodeChunk]:
        chunks = []
        services_m = re.search(r"^services:\s*\n(.*?)(?=^[a-z]|\Z)", source, re.DOTALL | re.MULTILINE)
        if services_m:
            svc_re = re.compile(r"^\s{2}(\w[\w\-]*):\s*$", re.MULTILINE)
            for sm in svc_re.finditer(services_m.group(0)):
                name = sm.group(1)
                line_no = source[:services_m.start() + sm.start()].count("\n")
                chunks.append(CodeChunk(
                    file=str(file_path), language="yaml",
                    type="module", name=f"service_{name}",
                    content="\n".join(lines[line_no:min(line_no + 30, len(lines))]),
                    start_line=line_no + 1, end_line=min(line_no + 30, len(lines)),
                    dependencies=[],
                    docstring=f"Docker Compose service: {name}",
                ))
        return chunks

    def _parse_k8s(self, file_path, source, lines) -> List[CodeChunk]:
        kind_m = re.search(r"^kind:\s*(\w+)", source, re.MULTILINE)
        name_m = re.search(r"^\s+name:\s*(\S+)", source, re.MULTILINE)
        kind = kind_m.group(1) if kind_m else "Resource"
        name = name_m.group(1) if name_m else file_path.stem
        return [CodeChunk(
            file=str(file_path), language="yaml",
            type="module", name=f"{kind}_{name}",
            content=source[:3000],
            start_line=1, end_line=len(lines), dependencies=[],
            docstring=f"Kubernetes {kind}: {name}",
        )]

    def _parse_generic_yaml(self, file_path, source, lines) -> List[CodeChunk]:
        top_keys = self._YAML_KEY_RE.findall(source)[:20]
        return [CodeChunk(
            file=str(file_path), language="yaml",
            type="module", name=file_path.stem,
            content=source[:3000],
            start_line=1, end_line=len(lines),
            dependencies=[],
            docstring=f"YAML config. Top-level keys: {', '.join(top_keys[:10])}",
        )]
