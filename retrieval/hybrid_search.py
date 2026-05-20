import re
from typing import Any, AsyncIterator, Dict, List, Optional

from rank_bm25 import BM25Okapi

from vectordb.base_store import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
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
    return [
        SearchResult(id=sid, score=scores[sid], metadata=id_to_result[sid].metadata)
        for sid in sorted_ids
    ]


class HybridSearch:
    def __init__(self, vector_store, embedder, alpha: float = 0.7):
        self._store = vector_store
        self._embedder = embedder
        self._alpha = alpha
        # Pre-built full-corpus BM25 index (populated at server startup)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_payloads: List[dict] = []

    # -------------------------------------------------------------------------
    # BM25 lifecycle
    # -------------------------------------------------------------------------

    async def build_full_bm25_index(self, collection: str = "code_chunks"):
        """Pre-build BM25 over entire corpus. Call once at server startup."""
        if not hasattr(self._store, "scroll_all"):
            logger.warning("Vector store does not support scroll_all; BM25 will use per-query corpus")
            return
        logger.info("Building full-corpus BM25 index…")
        self._bm25_payloads = await self._store.scroll_all(collection)
        tokenized = [_tokenize(p.get("content", "")) for p in self._bm25_payloads]
        self._bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index ready: {len(self._bm25_payloads)} documents")

    def invalidate_bm25(self):
        """Call after incremental ingestion so next query triggers a rebuild."""
        self._bm25 = None
        self._bm25_payloads = []

    # -------------------------------------------------------------------------
    # Standard search
    # -------------------------------------------------------------------------

    async def search(
        self,
        query: str,
        collection: str = "code_chunks",
        top_k: int = 20,
        filter: Optional[Dict[str, Any]] = None,
        alpha: Optional[float] = None,
    ) -> List[SearchResult]:
        effective_alpha = alpha if alpha is not None else self._alpha

        query_vector = await self._embedder.embed_one(query)
        vector_results = await self._store.search(
            collection=collection,
            query_vector=query_vector,
            top_k=top_k,
            filter=filter,
        )

        if not vector_results:
            return []

        keyword_results = self._bm25_search(query, vector_results, top_k)
        return _reciprocal_rank_fusion(vector_results, keyword_results, alpha=effective_alpha)[:top_k]

    # -------------------------------------------------------------------------
    # Streaming search (yields results as they arrive from vector store)
    # -------------------------------------------------------------------------

    async def search_stream(
        self,
        query: str,
        collection: str = "code_chunks",
        top_k: int = 20,
        filter: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[SearchResult]:
        query_vector = await self._embedder.embed_one(query)
        results = await self._store.search(
            collection=collection,
            query_vector=query_vector,
            top_k=top_k,
            filter=filter,
        )
        for r in results:
            yield r

    # -------------------------------------------------------------------------
    # BM25 helpers
    # -------------------------------------------------------------------------

    def _bm25_search(
        self,
        query: str,
        fallback_corpus: List[SearchResult],
        top_k: int,
    ) -> List[SearchResult]:
        tokens = _tokenize(query)

        if self._bm25 is not None and self._bm25_payloads:
            # Full-corpus BM25
            scores = self._bm25.get_scores(tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            return [
                SearchResult(
                    id=self._bm25_payloads[i].get("chunk_id", str(i)),
                    score=float(scores[i]),
                    metadata=self._bm25_payloads[i],
                )
                for i in top_indices
                if scores[i] > 0
            ]

        # Per-query fallback: BM25 over vector results only
        corpus = [r.metadata.get("content", "") for r in fallback_corpus]
        tokenized = [_tokenize(doc) for doc in corpus]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(tokens)
        keyword_results = [
            SearchResult(id=r.id, score=float(scores[i]), metadata=r.metadata)
            for i, r in enumerate(fallback_corpus)
        ]
        keyword_results.sort(key=lambda x: x.score, reverse=True)
        return keyword_results
