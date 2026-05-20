from typing import List

from .base_embedder import BaseEmbedder
from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

_DIMS = {"voyage-code-2": 1536, "voyage-2": 1024, "voyage-large-2": 1536}


class VoyageEmbedder(BaseEmbedder):
    def __init__(self, model: str = "voyage-code-2", api_key: str = ""):
        self._model = model
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            import voyageai
            self._client = voyageai.AsyncClient(api_key=self._api_key)
        return self._client

    @property
    def dimensions(self) -> int:
        return _DIMS.get(self._model, 1024)

    @with_retry(max_attempts=3, base_delay=2.0)
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        client = self._get_client()
        result = await client.embed(texts, model=self._model, input_type="document")
        return result.embeddings
