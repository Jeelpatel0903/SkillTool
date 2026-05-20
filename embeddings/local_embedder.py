import asyncio
from typing import List

import httpx

from .base_embedder import BaseEmbedder
from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)


class LocalEmbedder(BaseEmbedder):
    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dims = 768

    @property
    def dimensions(self) -> int:
        return self._dims

    @with_retry(max_attempts=3, base_delay=1.0)
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=120.0) as client:
            tasks = [self._embed_one(client, text) for text in texts]
            results = await asyncio.gather(*tasks)
        return list(results)

    async def _embed_one(self, client: httpx.AsyncClient, text: str) -> List[float]:
        resp = await client.post(
            f"{self._base_url}/api/embeddings",
            json={"model": self._model, "prompt": text},
        )
        resp.raise_for_status()
        data = resp.json()
        embedding = data.get("embedding", [])
        if embedding:
            self._dims = len(embedding)
        return embedding
