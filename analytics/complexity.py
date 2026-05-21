import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_SUPPORTED = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".cs",
              ".php", ".rb", ".kt", ".swift", ".cpp", ".c"}


@dataclass
class FunctionMetrics:
    name: str
    file: str
    start_line: int
    end_line: int
    cyclomatic_complexity: int
    nesting_depth: int
    line_count: int
    param_count: int
    cognitive_complexity: int


@dataclass
class FileMetrics:
    file: str
    language: str
    total_lines: int
    function_count: int
    class_count: int
    avg_complexity: float
    max_complexity: int
    max_nesting: int
    functions: List[FunctionMetrics] = field(default_factory=list)


class ComplexityAnalyzer:
    _BRANCH_KEYWORDS_PY = frozenset({
        ast.If, ast.For, ast.While, ast.ExceptHandler,
        ast.With, ast.Assert, ast.comprehension,
    })
    _BRANCH_RE = re.compile(
        r"\b(if|elif|else|for|while|case|catch|except|and|or|&&|\|\|)\b", re.I
    )
    _FUNC_RE = re.compile(
        r"\b(?:function|func|def|fn|fun|method|sub)\b\s+\w+\s*\(", re.I
    )

    def analyze_file(self, file_path: Path) -> Optional[FileMetrics]:
        if file_path.suffix.lower() not in _SUPPORTED:
            return None
        if file_path.suffix.lower() == ".py":
            return self._analyze_python(file_path)
        return self._analyze_generic(file_path)

    def analyze_repo(self, repo_path: str, extensions=None) -> List[FileMetrics]:
        root = Path(repo_path)
        exts = extensions or _SUPPORTED
        results = []
        for f in root.rglob("*"):
            if f.is_file() and f.suffix.lower() in exts:
                try:
                    m = self.analyze_file(f)
                    if m:
                        results.append(m)
                except Exception as e:
                    logger.debug(f"Complexity skipped {f}: {e}")
        return results

    def _analyze_python(self, file_path: Path) -> Optional[FileMetrics]:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return self._analyze_generic(file_path)

        lines = source.splitlines()
        functions: List[FunctionMetrics] = []
        class_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = self._cyclomatic_py(node)
                nd = self._nesting_py(node)
                cog = self._cognitive_py(node)
                end = getattr(node, "end_lineno", node.lineno)
                functions.append(FunctionMetrics(
                    name=node.name, file=str(file_path),
                    start_line=node.lineno, end_line=end,
                    cyclomatic_complexity=cc, nesting_depth=nd,
                    line_count=end - node.lineno + 1,
                    param_count=len(node.args.args),
                    cognitive_complexity=cog,
                ))

        avg_cc = sum(f.cyclomatic_complexity for f in functions) / max(1, len(functions))
        return FileMetrics(
            file=str(file_path), language="python",
            total_lines=len(lines), function_count=len(functions),
            class_count=class_count,
            avg_complexity=round(avg_cc, 2),
            max_complexity=max((f.cyclomatic_complexity for f in functions), default=1),
            max_nesting=max((f.nesting_depth for f in functions), default=0),
            functions=functions,
        )

    def _cyclomatic_py(self, node) -> int:
        count = 1
        for child in ast.walk(node):
            if type(child) in self._BRANCH_KEYWORDS_PY:
                count += 1
            elif isinstance(child, ast.BoolOp):
                count += len(child.values) - 1
        return count

    def _nesting_py(self, node) -> int:
        nesting_nodes = {ast.If, ast.For, ast.While, ast.With, ast.Try,
                         ast.ExceptHandler, ast.AsyncWith, ast.AsyncFor}

        def _depth(n, d=0) -> int:
            inc = 1 if type(n) in nesting_nodes else 0
            children = [_depth(c, d + inc) for c in ast.iter_child_nodes(n)]
            return max(children) if children else d + inc

        return _depth(node)

    def _cognitive_py(self, node) -> int:
        score = 0

        def _walk(n, depth=0):
            nonlocal score
            if isinstance(n, (ast.If, ast.For, ast.While, ast.ExceptHandler)):
                score += depth + 1
                depth += 1
            for child in ast.iter_child_nodes(n):
                _walk(child, depth)

        _walk(node)
        return score

    def _analyze_generic(self, file_path: Path) -> Optional[FileMetrics]:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        lines = source.splitlines()
        branch_count = len(self._BRANCH_RE.findall(source))
        fn_count = len(self._FUNC_RE.findall(source))
        lang_map = {
            ".java": "java", ".go": "go", ".rs": "rust", ".ts": "typescript",
            ".tsx": "typescript", ".js": "javascript", ".jsx": "javascript",
            ".cs": "csharp", ".php": "php", ".rb": "ruby", ".kt": "kotlin",
            ".swift": "swift", ".cpp": "cpp", ".c": "c",
        }
        lang = lang_map.get(file_path.suffix.lower(), "unknown")
        avg_cc = float(branch_count // max(1, fn_count)) if fn_count else float(branch_count)
        return FileMetrics(
            file=str(file_path), language=lang,
            total_lines=len(lines), function_count=fn_count,
            class_count=0,
            avg_complexity=round(avg_cc, 2),
            max_complexity=branch_count,
            max_nesting=0, functions=[],
        )
