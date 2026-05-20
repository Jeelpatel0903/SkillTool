from typing import List, Optional

from vectordb.base_store import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """Score-based reranker. Can be extended with cross-encoder or Cohere."""

    def __init__(self, top_k: int = 10):
        self._top_k = top_k

    def rerank(self, query: str, results: List[SearchResult], top_k: Optional[int] = None) -> List[SearchResult]:
        limit = top_k or self._top_k
        # Default: sort by existing score (vector/RRF score)
        sorted_results = sorted(results, key=lambda r: r.score, reverse=True)
        return sorted_results[:limit]
