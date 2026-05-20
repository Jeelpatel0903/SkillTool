from typing import List, Optional

from vectordb.base_store import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """Cross-encoder reranker. Falls back to score-sort if model not configured."""

    def __init__(self, model_name: Optional[str] = None, top_k: int = 10):
        self._top_k = top_k
        self._model = None
        if model_name:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(model_name, max_length=512)
                logger.info(f"Cross-encoder reranker loaded: {model_name}")
            except ImportError:
                logger.warning("sentence-transformers not available, falling back to score sort")
            except Exception as e:
                logger.warning(f"Could not load reranker model {model_name}: {e}")

    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        limit = top_k or self._top_k
        if not results:
            return []

        if self._model is None:
            return sorted(results, key=lambda r: r.score, reverse=True)[:limit]

        # Cross-encoder scores each (query, content) pair
        pairs = [
            (query, r.metadata.get("content", "")[:512])
            for r in results
        ]
        scores = self._model.predict(pairs, show_progress_bar=False)

        scored = list(zip(results, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)

        for result, score in scored:
            result.score = float(score)

        return [r for r, _ in scored[:limit]]
