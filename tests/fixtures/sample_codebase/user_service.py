"""User service layer for managing user accounts."""
from typing import List, Optional


class UserService:
    def __init__(self, user_repository):
        self._repo = user_repository

    def get_user(self, user_id: int) -> Optional[dict]:
        """Fetch a user by ID."""
        return self._repo.find_by_id(user_id)

    def create_user(self, name: str, email: str) -> dict:
        """Create a new user account."""
        if self._repo.find_by_email(email):
            raise ValueError(f"Email already in use: {email}")
        return self._repo.save({"name": name, "email": email})

    def list_users(self, page: int = 1, page_size: int = 20) -> List[dict]:
        """Return paginated list of users."""
        return self._repo.find_all(offset=(page - 1) * page_size, limit=page_size)

    def delete_user(self, user_id: int) -> bool:
        """Remove a user from the system."""
        user = self._repo.find_by_id(user_id)
        if not user:
            return False
        self._repo.delete(user_id)
        return True
