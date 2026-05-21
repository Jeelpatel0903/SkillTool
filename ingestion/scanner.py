import asyncio
import subprocess
from pathlib import Path
from typing import AsyncIterator, List, Optional
import pathspec

from utils.logger import get_logger

logger = get_logger(__name__)

# Priority: important architectural files first, tests last
_PRIORITY_PATTERNS = [
    ("controller", 1),
    ("service", 1),
    ("repository", 1),
    ("middleware", 2),
    ("model", 2),
    ("schema", 2),
    ("interface", 2),
    ("handler", 2),
    ("config", 3),
    ("util", 4),
    ("helper", 4),
    ("test", 10),
    ("spec", 10),
]

SUPPORTED_EXTENSIONS = {
    ".py", ".cs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".java", ".go", ".rs", ".rb", ".rake", ".php",
    ".kt", ".kts", ".swift",
    ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp",
    ".sql", ".yaml", ".yml", ".json", ".toml",
    ".html", ".htm", ".jinja", ".jinja2", ".j2",
    ".css", ".scss", ".sass", ".less",
    ".vue", ".svelte",
    ".sh", ".bash", ".zsh", ".fish",
    ".md", ".txt",
}


def _file_priority(path: Path) -> int:
    name_lower = path.name.lower()
    for pattern, priority in _PRIORITY_PATTERNS:
        if pattern in name_lower:
            return priority
    return 5


def _get_git_files(repo_path: Path) -> Optional[List[Path]]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            return [repo_path / line for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return None


def _get_changed_files(repo_path: Path, base_ref: str = "HEAD") -> List[Path]:
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", base_ref],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return [repo_path / line for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


async def scan_repo(
    repo_path: str,
    exclude_patterns: List[str],
    incremental: bool = False,
    base_ref: str = "HEAD",
) -> AsyncIterator[Path]:
    root = Path(repo_path).resolve()
    spec = pathspec.PathSpec.from_lines("gitwildmatch", exclude_patterns)

    if incremental:
        changed = _get_changed_files(root, base_ref)
        files = [f for f in changed if f.suffix in SUPPORTED_EXTENSIONS and f.exists()]
        logger.info(f"Incremental scan: {len(files)} changed files")
    else:
        git_files = _get_git_files(root)
        if git_files is not None:
            files = [f for f in git_files if f.suffix in SUPPORTED_EXTENSIONS and f.exists()]
            logger.info(f"Git scan: {len(files)} tracked files")
        else:
            files = [
                f for f in root.rglob("*")
                if f.is_file() and f.suffix in SUPPORTED_EXTENSIONS
            ]
            logger.info(f"Filesystem scan: {len(files)} files")

    # Filter excluded + sort by priority
    def _rel(f: Path) -> str:
        try:
            return str(f.relative_to(root))
        except ValueError:
            return str(f)

    filtered = [f for f in files if not spec.match_file(_rel(f))]
    filtered.sort(key=_file_priority)

    for f in filtered:
        yield f
        await asyncio.sleep(0)  # yield control
