from collections import deque
from typing import Dict, List, Set

from .graph_store import GraphStore


class GraphTraversal:
    def __init__(self, graph_store: GraphStore):
        self._store = graph_store

    def find_callers(self, symbol: str, repo_id: str, depth: int = 2) -> List[Dict]:
        """BFS: who calls/imports `symbol`, up to `depth` hops."""
        visited: Set[str] = set()
        results = []
        queue = deque([(symbol, 0)])

        while queue:
            current, level = queue.popleft()
            if level >= depth or current in visited:
                continue
            visited.add(current)

            callers = self._store.get_callers(current, repo_id)
            for caller in callers:
                caller["depth"] = level + 1
                caller["via"] = current
                results.append(caller)
                queue.append((caller["name"], level + 1))

        return results

    def find_dependencies(self, symbol: str, repo_id: str, depth: int = 2) -> List[Dict]:
        """BFS: what does `symbol` depend on, up to `depth` hops."""
        visited: Set[str] = set()
        results = []
        queue = deque([(symbol, 0)])

        while queue:
            current, level = queue.popleft()
            if level >= depth or current in visited:
                continue
            visited.add(current)

            deps = self._store.get_dependencies(current, repo_id)
            for dep in deps:
                dep_entry = {
                    "target": dep["target"],
                    "edge_type": dep["edge_type"],
                    "depth": level + 1,
                    "via": current,
                }
                results.append(dep_entry)
                queue.append((dep["target"], level + 1))

        return results

    def get_impact_set(self, symbol: str, repo_id: str) -> List[Dict]:
        """All symbols that would break if `symbol` changed (transitive callers)."""
        return self.find_callers(symbol, repo_id, depth=5)

    def format_callers(self, callers: List[Dict]) -> str:
        if not callers:
            return "No callers found in the indexed codebase."
        lines = ["Callers (who uses this symbol):"]
        for c in callers[:20]:
            indent = "  " * c.get("depth", 1)
            lines.append(f"{indent}→ {c['name']} ({c['file']}) [{c['edge_type']}]")
        return "\n".join(lines)

    def format_dependencies(self, deps: List[Dict]) -> str:
        if not deps:
            return "No dependencies found."
        lines = ["Dependencies (what this symbol uses):"]
        for d in deps[:20]:
            indent = "  " * d.get("depth", 1)
            lines.append(f"{indent}→ {d['target']} [{d['edge_type']}]")
        return "\n".join(lines)
