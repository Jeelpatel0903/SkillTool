from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ingestion.models import IndexedChunk


class SearchResult:
    def __init__(self, id: str, score: float, metadata: dict):
        self.id = id
        self.score = score
        self.metadata = metadata


class BaseVectorStore(ABC):
    @abstractmethod
    async def ensure_collections(self, vector_size: int):
        """Create collections if they don't exist."""
        ...

    @abstractmethod
    async def upsert(self, collection: str, chunks: List[IndexedChunk]):
        """Insert or update chunks in the collection."""
        ...

    @abstractmethod
    async def search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
        alpha: float = 0.7,
    ) -> List[SearchResult]:
        """Hybrid vector + keyword search."""
        ...

    @abstractmethod
    async def delete_by_filter(self, collection: str, filter: Dict[str, Any]):
        """Delete all points matching the filter."""
        ...

    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """Return collection stats: {collection_name: point_count}."""
        ...

    @abstractmethod
    async def delete_repo(self, repo_id: str):
        """Remove all points belonging to a repo_id."""
        ...

    async def scroll_all(self, collection: str, batch_size: int = 1000) -> List[dict]:
        """Scroll all payloads in a collection (for BM25 pre-build). Override in subclasses."""
        return []
