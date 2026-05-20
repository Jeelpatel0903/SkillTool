import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, requests_per_minute: int = 60):
        self._rpm = requests_per_minute
        self._windows: dict = defaultdict(deque)

    def check(self, client_id: str):
        """Raise 429 if client exceeds rate limit."""
        now = time.monotonic()
        window = self._windows[client_id]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= self._rpm:
            raise HTTPException(429, f"Rate limit exceeded ({self._rpm} req/min)")
        window.append(now)

    def get_client_id(self, request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        return forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
