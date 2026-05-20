from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from vectordb.base_store import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    import re
    return re.findall(r"\w+", text.lower())


def _reciprocal_rank_fusion(
    vector_results: List[SearchResult],
    keyword_results: List[SearchResult],
    alpha: float = 0.7,
    k: int = 60,
) -> List[SearchResult]:
    scores: Dict[str, float] = {}
    id_to_result: Dict[str, SearchResult] = {}

    for rank, result in enumerate(vector_results):
        scores[result.id] = scores.get(result.id, 0) + alpha * (1.0 / (k + rank + 1))
        id_to_result[result.id] = result

    for rank, result in enumerate(keyword_results):
        scores[result.id] = scores.get(result.id, 0) + (1 - alpha) * (1.0 / (k + rank + 1))
        id_to_result[result.id] = result

    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [SearchResult(id=sid, score=scores[sid], metadata=id_to_result[sid].metadata)
            for sid in sorted_ids]


class HybridSearch:
    def __init__(self, vector_store, embedder, alpha: float = 0.7):
        self._store = vector_store
        self._embedder = embedder
        self._alpha = alpha

    async def search(
        self,
        query: str,
        collection: str = "code_chunks",
        top_k: int = 20,
        filter: Optional[Dict[str, Any]] = None,
        alpha: Optional[float] = None,
    ) -> List[SearchResult]:
        effective_alpha = alpha if alpha is not None else self._alpha

        # Vector search
        query_vector = await self._embedder.embed_one(query)
        vector_results = await self._store.search(
            collection=collection,
            query_vector=query_vector,
            top_k=top_k,
            filter=filter,
        )

        if not vector_results:
            return []

        # BM25 keyword search over retrieved corpus
        corpus = [r.metadata.get("content", "") for r in vector_results]
        tokenized = [_tokenize(doc) for doc in corpus]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(_tokenize(query))

        keyword_results = [
            SearchResult(id=r.id, score=float(scores[i]), metadata=r.metadata)
            for i, r in enumerate(vector_results)
        ]
        keyword_results.sort(key=lambda x: x.score, reverse=True)

        return _reciprocal_rank_fusion(vector_results, keyword_results, alpha=effective_alpha)[:top_k]
