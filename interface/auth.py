import hashlib
import os

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """Optional API key guard. Disabled when RAG_API_KEY env var is not set."""
    expected = os.getenv("RAG_API_KEY", "")
    if not expected:
        return  # Auth disabled
    if not api_key:
        raise HTTPException(401, "X-API-Key header required")
    # Constant-time comparison via hash
    if (hashlib.sha256(api_key.encode()).hexdigest()
            != hashlib.sha256(expected.encode()).hexdigest()):
        raise HTTPException(401, "Invalid API key")
