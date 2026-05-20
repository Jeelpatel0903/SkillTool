import re
from typing import List

from ingestion.models import ChunkMetadata
from .graph_store import Edge


# Patterns for inline call detection (supplement dependency list)
_CALL_PATTERNS = [
    re.compile(r"(\w+)\s*\("),          # func_call(
    re.compile(r"new\s+(\w+)\s*\("),    # new ClassName(
    re.compile(r":\s*(\w+)(?:\s*[{,])", re.I),  # C# inheritance : BaseClass
    re.compile(r"extends\s+(\w+)", re.I),        # TS/JS extends
    re.compile(r"implements\s+(\w+)", re.I),     # TS/Java implements
]

_NOISE_WORDS = {
    "if", "else", "while", "for", "return", "true", "false", "null",
    "new", "void", "int", "str", "bool", "float", "var", "let", "const",
    "async", "await", "public", "private", "protected", "static", "class",
    "def", "import", "from", "self", "this", "super", "base",
}


class GraphExtractor:
    def extract_edges(self, chunk: ChunkMetadata) -> List[Edge]:
        edges: List[Edge] = []

        # 1. Direct dependencies (from parser — imports, base classes)
        for dep in chunk.dependencies:
            dep = dep.strip()
            if dep and dep not in _NOISE_WORDS:
                edges.append(Edge(
                    repo_id=chunk.repo_id,
                    source_file=chunk.file,
                    source_name=chunk.name,
                    target_name=dep,
                    edge_type="import",
                ))

        # 2. Call patterns from content
        for pattern in _CALL_PATTERNS:
            for m in pattern.finditer(chunk.content):
                target = m.group(1)
                if target and len(target) > 2 and target not in _NOISE_WORDS:
                    edges.append(Edge(
                        repo_id=chunk.repo_id,
                        source_file=chunk.file,
                        source_name=chunk.name,
                        target_name=target,
                        edge_type="call",
                    ))

        # Deduplicate
        seen = set()
        unique = []
        for e in edges:
            key = (e.source_name, e.target_name, e.edge_type)
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return unique
