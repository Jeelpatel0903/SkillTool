from typing import List

from .base_embedder import BaseEmbedder
from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536}


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = "text-embedding-3-small", api_key: str = ""):
        self._model = model
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self._api_key)
        return self._client

    @property
    def dimensions(self) -> int:
        return _DIMS.get(self._model, 1536)

    @with_retry(max_attempts=3, base_delay=2.0)
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        client = self._get_client()
        # OpenAI allows up to 2048 inputs per request
        response = await client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
