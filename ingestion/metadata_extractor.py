import re
from pathlib import Path

from ingestion.models import CodeChunk, ChunkMetadata

# Layer detection: path/name patterns → layer label
_LAYER_PATTERNS = [
    (re.compile(r"controller", re.I), "controller"),
    (re.compile(r"service", re.I), "service"),
    (re.compile(r"repositor|repo\b", re.I), "repository"),
    (re.compile(r"middleware", re.I), "middleware"),
    (re.compile(r"\bmodel\b|entity|domain", re.I), "model"),
    (re.compile(r"schema|dto|viewmodel|request|response", re.I), "schema"),
    (re.compile(r"test|spec\b", re.I), "test"),
    (re.compile(r"config|settings|options", re.I), "config"),
    (re.compile(r"util|helper|common|shared", re.I), "util"),
    (re.compile(r"migration|seed", re.I), "migration"),
    (re.compile(r"component", re.I), "component"),
    (re.compile(r"hook\b", re.I), "hook"),
]

# Technology detection: path/extension patterns
_TECH_PATTERNS = [
    # Extension-based detection takes priority — order matters
    (re.compile(r"\.py$"), "python"),
    (re.compile(r"\.tsx?$|\.jsx?$"), "typescript"),
    (re.compile(r"\.cs$|\.csproj$"), "dotnet"),
    (re.compile(r"\.java$"), "java"),
    (re.compile(r"\.go$"), "go"),
    (re.compile(r"\.rs$"), "rust"),
    # Framework hints (only applied if no extension matched)
    (re.compile(r"aspnet|dotnet", re.I), "dotnet"),
    (re.compile(r"django|flask|fastapi", re.I), "python"),
    (re.compile(r"react|angular|vue|next\.config|nuxt", re.I), "typescript"),
    (re.compile(r"spring|maven|gradle", re.I), "java"),
]

# Design pattern detection: content keywords
_PATTERN_KEYWORDS = [
    ({"repository", "findbyid", "findall", "save", "delete", "irepository"}, "repository"),
    ({"factory", "create", "builder", "build"}, "factory"),
    ({"singleton", "instance", "getinstance"}, "singleton"),
    ({"decorator", "wrapper", "@"}, "decorator"),
    ({"observer", "subscriber", "publish", "subscribe", "event"}, "observer"),
    ({"command", "execute", "undo", "redo"}, "command"),
    ({"strategy", "algorithm"}, "strategy"),
    ({"adapter", "wrapper", "convert"}, "adapter"),
]


def _detect_layer(file_path: str, name: str) -> str:
    combined = f"{file_path}/{name}".lower()
    for pattern, layer in _LAYER_PATTERNS:
        if pattern.search(combined):
            return layer
    return "unknown"


def _detect_technology(file_path: str) -> str:
    for pattern, tech in _TECH_PATTERNS:
        if pattern.search(file_path):
            return tech
    ext = Path(file_path).suffix.lower()
    return {".cs": "dotnet", ".py": "python", ".ts": "typescript",
            ".tsx": "typescript", ".js": "javascript", ".java": "java",
            ".go": "go", ".rs": "rust"}.get(ext, "generic")


def _detect_pattern(content: str, name: str) -> str:
    words = set(re.findall(r"\w+", (content + " " + name).lower()))
    for keywords, pattern_name in _PATTERN_KEYWORDS:
        if len(words & keywords) >= 2:
            return pattern_name
    return ""


def extract_metadata(chunk: CodeChunk, repo_id: str, file_hash: str) -> ChunkMetadata:
    layer = _detect_layer(chunk.file, chunk.name)
    technology = _detect_technology(chunk.file)
    pattern = _detect_pattern(chunk.content, chunk.name)
    is_interface = chunk.type == "interface" or chunk.name.startswith("I") and chunk.name[1:2].isupper()
    is_test = layer == "test" or "test" in chunk.file.lower() or "spec" in chunk.file.lower()

    return ChunkMetadata(
        repo_id=repo_id,
        file=chunk.file,
        language=chunk.language,
        layer=layer,
        technology=technology,
        pattern=pattern,
        type=chunk.type,
        name=chunk.name,
        content=chunk.content,
        is_interface=is_interface,
        is_test=is_test,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        file_hash=file_hash,
        dependencies=chunk.dependencies,
    )
