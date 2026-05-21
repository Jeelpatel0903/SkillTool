import re
from pathlib import Path
from typing import List, Literal, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

DiagramType = Literal["dependency", "callgraph", "architecture"]


class DiagramGenerator:
    def __init__(self, graph_store):
        self._store = graph_store

    def generate(
        self,
        repo_id: str,
        diagram_type: DiagramType = "dependency",
        symbol: Optional[str] = None,
        max_nodes: int = 50,
    ) -> str:
        if diagram_type == "dependency":
            return self._dependency(repo_id, symbol, max_nodes)
        elif diagram_type == "callgraph":
            return self._callgraph(repo_id, symbol, max_nodes)
        elif diagram_type == "architecture":
            return self._architecture(repo_id, max_nodes)
        return f"graph LR\n    note[Unknown diagram type: {diagram_type}]"

    def _dependency(self, repo_id: str, symbol: Optional[str], max_nodes: int) -> str:
        lines = ["graph LR"]
        edges = self._get_all_edges(repo_id, max_nodes * 2)
        if not edges:
            return f"graph LR\n    note[No dependency data for repo: {repo_id}]"

        if symbol:
            center = self._nid(symbol)
            lines.append(f"    {center}[{symbol}]:::center")
            lines.append("    classDef center fill:#ff9999,stroke:#333,stroke-width:2px")
            shown = 0
            for e in edges:
                if e["source"] == symbol and shown < max_nodes // 2:
                    tid = self._nid(e["target"])
                    lines.append(f"    {center} -->|{e['edge_type']}| {tid}[\"{e['target']}\"]")
                    shown += 1
                elif e["target"] == symbol and shown < max_nodes:
                    sid = self._nid(e["source"])
                    lines.append(f"    {sid}[\"{e['source']}\"] -->|{e['edge_type']}| {center}")
                    shown += 1
        else:
            seen: set = set()
            for e in edges[:max_nodes]:
                sid, tid = self._nid(e["source"]), self._nid(e["target"])
                if sid not in seen:
                    lines.append(f"    {sid}[\"{e['source']}\"]")
                    seen.add(sid)
                if tid not in seen:
                    lines.append(f"    {tid}[\"{e['target']}\"]")
                    seen.add(tid)
                lines.append(f"    {sid} --> {tid}")

        return "\n".join(lines)

    def _callgraph(self, repo_id: str, symbol: Optional[str], max_nodes: int) -> str:
        if not symbol:
            return "graph LR\n    note[Specify --symbol for call graph]"
        try:
            from graph.traversal import GraphTraversal
            t = GraphTraversal(self._store)
            callers = t.find_callers(symbol, repo_id, depth=2)
            deps = t.find_dependencies(symbol, repo_id, depth=2)
        except Exception as e:
            return f"graph LR\n    error[Error: {e}]"

        lines = ["graph TD"]
        center = self._nid(symbol)
        lines.append(f"    {center}[{symbol}]:::center")
        lines.append("    classDef center fill:#ff9999,stroke:#333,stroke-width:2px")
        for c in (callers or [])[:max_nodes // 2]:
            name = c if isinstance(c, str) else c.get("name", str(c))
            nid = self._nid(name)
            lines.append(f"    {nid}[\"{name}\"] --> {center}")
        for d in (deps or [])[:max_nodes // 2]:
            name = d if isinstance(d, str) else d.get("target", str(d))
            nid = self._nid(name)
            lines.append(f"    {center} --> {nid}[\"{name}\"]")
        return "\n".join(lines)

    def _architecture(self, repo_id: str, max_nodes: int) -> str:
        edges = self._get_all_edges(repo_id, max_nodes * 2)
        if not edges:
            return f"graph LR\n    note[No graph data for repo: {repo_id}]"

        from collections import defaultdict
        layers: dict = defaultdict(set)
        for e in edges[:max_nodes]:
            layer = self._infer_layer(e.get("source_file", ""))
            layers[layer].add(e["source"])

        lines = ["graph TD"]
        for layer, nodes in sorted(layers.items()):
            safe_layer = re.sub(r"[^a-zA-Z0-9]", "_", layer)
            lines.append(f"    subgraph {safe_layer}[{layer}]")
            for node in list(nodes)[:10]:
                lines.append(f"        {self._nid(node)}[\"{node}\"]")
            lines.append("    end")
        return "\n".join(lines)

    def _get_all_edges(self, repo_id: str, limit: int) -> List[dict]:
        try:
            rows = self._store._conn.execute(
                "SELECT source_file, source_name, target_name, edge_type "
                "FROM code_edges WHERE repo_id=? LIMIT ?",
                (repo_id, limit),
            ).fetchall()
            return [{"source_file": r[0], "source": r[1], "target": r[2], "edge_type": r[3]}
                    for r in rows]
        except Exception as e:
            logger.warning(f"Failed to get edges: {e}")
            return []

    def _nid(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)[:30]

    def _infer_layer(self, file_path: str) -> str:
        fp = (file_path or "").lower()
        for kw in ("controller", "service", "repository", "model", "middleware", "util", "hook"):
            if kw in fp:
                return kw
        return "other"
