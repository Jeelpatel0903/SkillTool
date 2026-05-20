import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional


class IndexCache:
    def __init__(self, db_path: str = ".rag_cache.db"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS indexed_files (
                repo_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                indexed_at TEXT NOT NULL,
                chunk_count INTEGER DEFAULT 0,
                PRIMARY KEY (repo_id, file_path)
            )
        """)
        self._conn.commit()

    def get_file_hash(self, file_path: str) -> str:
        path = Path(file_path)
        if not path.exists():
            return ""
        content = path.read_bytes()
        return hashlib.sha256(content).hexdigest()

    def is_indexed(self, repo_id: str, file_path: str, current_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT file_hash FROM indexed_files WHERE repo_id=? AND file_path=?",
            (repo_id, file_path),
        ).fetchone()
        return row is not None and row[0] == current_hash

    def mark_indexed(self, repo_id: str, file_path: str, file_hash: str, chunk_count: int = 0):
        self._conn.execute(
            """
            INSERT OR REPLACE INTO indexed_files (repo_id, file_path, file_hash, indexed_at, chunk_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (repo_id, file_path, file_hash, datetime.utcnow().isoformat(), chunk_count),
        )
        self._conn.commit()

    def remove_file(self, repo_id: str, file_path: str):
        self._conn.execute(
            "DELETE FROM indexed_files WHERE repo_id=? AND file_path=?",
            (repo_id, file_path),
        )
        self._conn.commit()

    def get_all_files(self, repo_id: str) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT file_path, file_hash FROM indexed_files WHERE repo_id=?",
            (repo_id,),
        ).fetchall()
        return rows

    def get_stats(self, repo_id: str) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*), SUM(chunk_count) FROM indexed_files WHERE repo_id=?",
            (repo_id,),
        ).fetchone()
        return {"files": row[0] or 0, "chunks": row[1] or 0}

    def clear_repo(self, repo_id: str):
        self._conn.execute("DELETE FROM indexed_files WHERE repo_id=?", (repo_id,))
        self._conn.commit()

    def close(self):
        self._conn.close()
