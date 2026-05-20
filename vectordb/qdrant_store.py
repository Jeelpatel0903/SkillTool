from typing import Any, Dict, List, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest,
    SparseVectorParams,
    SparseIndexParams,
    NamedVector,
    NamedSparseVector,
    SparseVector,
)

from ingestion.models import IndexedChunk
from .base_store import BaseVectorStore, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)

COLLECTIONS = ["code_chunks", "knowledge_base", "pattern_catalog"]


class QdrantStore(BaseVectorStore):
    def __init__(
        self,
        url: str = "http://localhost:6333",
        api_key: Optional[str] = None,
        collection_prefix: str = "rag",
        vector_size: int = 768,
    ):
        self._url = url
        self._api_key = api_key
        self._prefix = collection_prefix
        self._vector_size = vector_size
        self._client: Optional[AsyncQdrantClient] = None

    def _col(self, name: str) -> str:
        return f"{self._prefix}_{name}"

    async def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(url=self._url, api_key=self._api_key)
        return self._client

    async def ensure_collections(self, vector_size: Optional[int] = None):
        size = vector_size or self._vector_size
        client = await self._get_client()
        existing = {c.name for c in await client.get_collections()}

        for name in COLLECTIONS:
            col_name = self._col(name)
            if col_name not in existing:
                await client.create_collection(
                    collection_name=col_name,
                    vectors_config=VectorParams(size=size, distance=Distance.COSINE),
                )
                logger.info(f"Created collection: {col_name}")

    async def upsert(self, collection: str, chunks: List[IndexedChunk]):
        if not chunks:
            return
        client = await self._get_client()
        col_name = self._col(collection)

        points = []
        for chunk in chunks:
            if not chunk.embedding:
                continue
            payload = chunk.metadata.model_dump()
            payload.pop("content", None)
            payload["content"] = chunk.metadata.content
            points.append(PointStruct(
                id=chunk.id,
                vector=chunk.embedding,
                payload=payload,
            ))

        if points:
            await client.upsert(collection_name=col_name, points=points)

    async def search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
        alpha: float = 0.7,
    ) -> List[SearchResult]:
        client = await self._get_client()
        col_name = self._col(collection)

        qdrant_filter = None
        if filter:
            conditions = []
            for key, value in filter.items():
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            if conditions:
                from qdrant_client.models import Filter as QFilter, Must
                qdrant_filter = QFilter(must=conditions)

        results = await client.search(
            collection_name=col_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [
            SearchResult(id=str(r.id), score=r.score, metadata=r.payload or {})
            for r in results
        ]

    async def delete_by_filter(self, collection: str, filter: Dict[str, Any]):
        client = await self._get_client()
        col_name = self._col(collection)

        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filter.items()
        ]
        if not conditions:
            return

        from qdrant_client.models import Filter as QFilter, FilterSelector
        await client.delete(
            collection_name=col_name,
            points_selector=FilterSelector(
                filter=QFilter(must=conditions)
            ),
        )

    async def get_stats(self) -> Dict[str, Any]:
        client = await self._get_client()
        stats = {}
        for name in COLLECTIONS:
            col_name = self._col(name)
            try:
                info = await client.get_collection(col_name)
                stats[name] = info.points_count or 0
            except Exception:
                stats[name] = 0
        return stats

    async def delete_repo(self, repo_id: str):
        for collection in COLLECTIONS:
            await self.delete_by_filter(collection, {"repo_id": repo_id})
        logger.info(f"Deleted all chunks for repo: {repo_id}")

    async def scroll_all(self, collection: str, batch_size: int = 1000) -> list:
        """Scroll all payloads in a collection for BM25 pre-building."""
        client = await self._get_client()
        col_name = self._col(collection)
        all_payloads = []
        offset = None
        try:
            while True:
                records, offset = await client.scroll(
                    collection_name=col_name,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                all_payloads.extend(r.payload or {} for r in records)
                if offset is None:
                    break
        except Exception as e:
            logger.warning(f"scroll_all failed for {col_name}: {e}")
        return all_payloads
