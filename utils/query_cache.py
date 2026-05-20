import hashlib
import json
import sqlite3
from datetime import datetime
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class QueryCache:
    def __init__(self, db_path: str = ".rag_cache.db", ttl_seconds: int = 3600):
        self._ttl = ttl_seconds
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS query_cache (
                query_hash TEXT PRIMARY KEY,
                query_text TEXT,
                result_json TEXT,
                created_at REAL,
                hit_count INTEGER DEFAULT 0
            )
        """)
        self._conn.commit()

    @staticmethod
    def _hash(query: str) -> str:
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def get(self, query: str) -> Optional[dict]:
        qhash = self._hash(query)
        row = self._conn.execute(
            "SELECT result_json, created_at FROM query_cache WHERE query_hash=?",
            (qhash,),
        ).fetchone()
        if not row:
            return None
        if (datetime.utcnow().timestamp() - row[1]) > self._ttl:
            self._conn.execute("DELETE FROM query_cache WHERE query_hash=?", (qhash,))
            self._conn.commit()
            return None
        self._conn.execute(
            "UPDATE query_cache SET hit_count=hit_count+1 WHERE query_hash=?", (qhash,)
        )
        self._conn.commit()
        return json.loads(row[0])

    def set(self, query: str, result: dict):
        qhash = self._hash(query)
        self._conn.execute(
            "INSERT OR REPLACE INTO query_cache "
            "(query_hash, query_text, result_json, created_at) VALUES (?,?,?,?)",
            (qhash, query, json.dumps(result), datetime.utcnow().timestamp()),
        )
        self._conn.commit()

    def invalidate(self):
        """Clear entire cache (call after re-ingestion)."""
        self._conn.execute("DELETE FROM query_cache")
        self._conn.commit()

    def get_stats(self) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(hit_count),0) FROM query_cache"
        ).fetchone()
        return {"cached_queries": row[0], "total_hits": row[1]}
