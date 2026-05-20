"""User repository — data access layer."""
from typing import List, Optional


class UserRepository:
    def __init__(self, db):
        self._db = db

    def find_by_id(self, user_id: int) -> Optional[dict]:
        return self._db.query("SELECT * FROM users WHERE id = ?", [user_id]).fetchone()

    def find_by_email(self, email: str) -> Optional[dict]:
        return self._db.query("SELECT * FROM users WHERE email = ?", [email]).fetchone()

    def find_all(self, offset: int = 0, limit: int = 20) -> List[dict]:
        return self._db.query("SELECT * FROM users LIMIT ? OFFSET ?", [limit, offset]).fetchall()

    def save(self, user: dict) -> dict:
        cursor = self._db.execute(
            "INSERT INTO users (name, email) VALUES (?, ?)",
            [user["name"], user["email"]]
        )
        return {**user, "id": cursor.lastrowid}

    def delete(self, user_id: int):
        self._db.execute("DELETE FROM users WHERE id = ?", [user_id])
