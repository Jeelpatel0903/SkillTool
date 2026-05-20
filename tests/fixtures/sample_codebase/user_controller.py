"""User HTTP controller."""
from typing import Optional


class UserController:
    def __init__(self, user_service):
        self._service = user_service

    def get_user(self, request, user_id: int):
        user = self._service.get_user(user_id)
        if not user:
            return {"error": "Not found"}, 404
        return user, 200

    def create_user(self, request):
        data = request.json()
        try:
            user = self._service.create_user(data["name"], data["email"])
            return user, 201
        except ValueError as e:
            return {"error": str(e)}, 400

    def list_users(self, request):
        page = int(request.query.get("page", 1))
        users = self._service.list_users(page=page)
        return {"users": users, "page": page}, 200
