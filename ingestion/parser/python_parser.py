import ast
from pathlib import Path
from typing import List, Optional

from ingestion.models import CodeChunk
from .base_parser import BaseParser


class PythonParser(BaseParser):
    def parse(self, file_path: Path) -> List[CodeChunk]:
        source = self._read_file(file_path)
        if not source:
            return []

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return self._fallback(file_path, source)

        chunks: List[CodeChunk] = []
        lines = source.splitlines()
        self._visit(tree, file_path, lines, source, chunks)
        return chunks

    def _visit(self, tree: ast.AST, file_path: Path, lines: list, source: str, chunks: List[CodeChunk]):
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not self._is_nested(tree, node):
                    chunks.append(self._function_chunk(node, file_path, lines))
            elif isinstance(node, ast.ClassDef):
                chunks.append(self._class_chunk(node, file_path, source, lines))

    def _is_nested(self, tree: ast.AST, target: ast.AST) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for child in ast.walk(node):
                    if child is target and child is not node:
                        return True
        return False

    def _function_chunk(self, node: ast.FunctionDef, file_path: Path, lines: list) -> CodeChunk:
        end_line = getattr(node, "end_lineno", node.lineno)
        content = "\n".join(lines[node.lineno - 1 : end_line])
        docstring = ast.get_docstring(node)
        args = [a.arg for a in node.args.args]
        return CodeChunk(
            file=str(file_path),
            language="python",
            type="function",
            name=node.name,
            content=content,
            start_line=node.lineno,
            end_line=end_line,
            dependencies=args,
            docstring=docstring,
        )

    def _class_chunk(self, node: ast.ClassDef, file_path: Path, source: str, lines: list) -> CodeChunk:
        end_line = getattr(node, "end_lineno", node.lineno)
        content = "\n".join(lines[node.lineno - 1 : end_line])
        docstring = ast.get_docstring(node)
        bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
        return CodeChunk(
            file=str(file_path),
            language="python",
            type="class",
            name=node.name,
            content=content,
            start_line=node.lineno,
            end_line=end_line,
            dependencies=bases,
            docstring=docstring,
        )

    def _fallback(self, file_path: Path, source: str) -> List[CodeChunk]:
        lines = source.splitlines()
        return [CodeChunk(
            file=str(file_path),
            language="python",
            type="module",
            name=file_path.stem,
            content=source,
            start_line=1,
            end_line=len(lines),
        )]
