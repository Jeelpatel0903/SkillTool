import sqlite3
from dataclasses import dataclass
from typing import List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Edge:
    repo_id: str
    source_file: str
    source_name: str
    target_name: str
    edge_type: str  # import | call | inherit | implement


class GraphStore:
    def __init__(self, db_path: str = ".rag_cache.db"):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS code_edges (
                repo_id      TEXT NOT NULL,
                source_file  TEXT NOT NULL,
                source_name  TEXT NOT NULL,
                target_name  TEXT NOT NULL,
                edge_type    TEXT NOT NULL DEFAULT 'import',
                PRIMARY KEY (repo_id, source_file, source_name, target_name, edge_type)
            );
            CREATE INDEX IF NOT EXISTS idx_edge_target
                ON code_edges(repo_id, target_name);
            CREATE INDEX IF NOT EXISTS idx_edge_source
                ON code_edges(repo_id, source_name);
        """)
        self._conn.commit()

    def upsert_edges(self, edges: List[Edge]):
        if not edges:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO code_edges "
            "(repo_id, source_file, source_name, target_name, edge_type) VALUES (?,?,?,?,?)",
            [(e.repo_id, e.source_file, e.source_name, e.target_name, e.edge_type) for e in edges],
        )
        self._conn.commit()

    def get_callers(self, target_name: str, repo_id: str) -> List[dict]:
        """Who directly calls/imports target_name?"""
        rows = self._conn.execute(
            "SELECT source_file, source_name, edge_type FROM code_edges "
            "WHERE repo_id=? AND target_name=?",
            (repo_id, target_name),
        ).fetchall()
        return [{"file": r[0], "name": r[1], "edge_type": r[2]} for r in rows]

    def get_dependencies(self, source_name: str, repo_id: str) -> List[dict]:
        """What does source_name call/import?"""
        rows = self._conn.execute(
            "SELECT source_file, target_name, edge_type FROM code_edges "
            "WHERE repo_id=? AND source_name=?",
            (repo_id, source_name),
        ).fetchall()
        return [{"file": r[0], "target": r[1], "edge_type": r[2]} for r in rows]

    def get_all_names(self, repo_id: str) -> List[str]:
        """All known symbol names for a repo (source + target)."""
        rows = self._conn.execute(
            "SELECT DISTINCT source_name FROM code_edges WHERE repo_id=? "
            "UNION SELECT DISTINCT target_name FROM code_edges WHERE repo_id=?",
            (repo_id, repo_id),
        ).fetchall()
        return [r[0] for r in rows]

    def delete_repo(self, repo_id: str):
        self._conn.execute("DELETE FROM code_edges WHERE repo_id=?", (repo_id,))
        self._conn.commit()

    def get_stats(self, repo_id: str) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM code_edges WHERE repo_id=?", (repo_id,)
        ).fetchone()
        return {"edges": row[0]}
