import re
from pathlib import Path
from typing import List

from ingestion.models import CodeChunk
from .typescript_parser import TypeScriptParser


class AngularParser(TypeScriptParser):
    _COMPONENT_DECORATOR_RE = re.compile(
        r"@Component\s*\(\s*\{([^}]+)\}\s*\)\s*(?:export\s+)?class\s+(\w+)", re.DOTALL
    )
    _INJECTABLE_RE = re.compile(
        r"@Injectable\s*\([^)]*\)\s*(?:export\s+)?class\s+(\w+)"
    )
    _NGMODULE_RE = re.compile(
        r"@NgModule\s*\(\s*\{([^}]*)\}\s*\)\s*(?:export\s+)?class\s+(\w+)", re.DOTALL
    )
    _DIRECTIVE_RE = re.compile(
        r"@Directive\s*\([^)]*\)\s*(?:export\s+)?class\s+(\w+)"
    )
    _PIPE_RE = re.compile(
        r"@Pipe\s*\([^)]*\)\s*(?:export\s+)?class\s+(\w+)"
    )
    _GUARD_RE = re.compile(
        r"@Injectable\s*\([^)]*\)\s*(?:export\s+)?class\s+(\w+Guard)"
    )
    _INPUT_RE = re.compile(r"@Input\(\)\s+(\w+)")
    _OUTPUT_RE = re.compile(r"@Output\(\)\s+(\w+)")
    _IMPORT_RE = re.compile(r"^import\s+.+from\s+['\"]([^'\"]+)['\"]", re.MULTILINE)

    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []
        lines = source.splitlines()
        imports = self._IMPORT_RE.findall(source)[:15]
        chunks: List[CodeChunk] = []

        # @Component
        for m in self._COMPONENT_DECORATOR_RE.finditer(source):
            decorator_meta = m.group(1)
            name = m.group(2)
            line_no = source[:m.start()].count("\n")
            end = self._find_block_end(lines, line_no)
            selector = re.search(r"selector\s*:\s*['\"]([^'\"]+)['\"]", decorator_meta)
            template = re.search(r"templateUrl\s*:\s*['\"]([^'\"]+)['\"]", decorator_meta)
            inputs = self._INPUT_RE.findall(source)
            outputs = self._OUTPUT_RE.findall(source)
            chunks.append(CodeChunk(
                file=str(file_path), language="angular",
                type="component", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
                docstring=(
                    f"Angular component. Selector: {selector.group(1) if selector else 'unknown'}. "
                    f"Template: {template.group(1) if template else 'inline'}. "
                    f"Inputs: {inputs[:5]}. Outputs: {outputs[:5]}."
                ),
            ))

        # @Injectable (services)
        for m in self._INJECTABLE_RE.finditer(source):
            name = m.group(1)
            if name.endswith("Guard"):
                continue
            line_no = source[:m.start()].count("\n")
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="angular",
                type="class", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
                docstring="Angular injectable service",
            ))

        # @NgModule
        for m in self._NGMODULE_RE.finditer(source):
            name = m.group(2)
            line_no = source[:m.start()].count("\n")
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="angular",
                type="module", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
                docstring="Angular NgModule",
            ))

        # @Directive
        for m in self._DIRECTIVE_RE.finditer(source):
            name = m.group(1)
            line_no = source[:m.start()].count("\n")
            end = self._find_block_end(lines, line_no)
            chunks.append(CodeChunk(
                file=str(file_path), language="angular",
                type="class", name=name,
                content="\n".join(lines[line_no:end]),
                start_line=line_no + 1, end_line=end,
                dependencies=imports,
                docstring="Angular directive",
            ))

        # Fallback to TypeScript parser if no Angular decorators found
        if not chunks:
            chunks = super().parse(file_path)
            for chunk in chunks:
                chunk.language = "angular"

        return chunks
