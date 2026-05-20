from typing import Any, Dict, List, Optional
import uuid

from ingestion.models import IndexedChunk
from .base_store import BaseVectorStore, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)

COLLECTIONS = ["code_chunks", "knowledge_base", "pattern_catalog"]


class ChromaStore(BaseVectorStore):
    def __init__(self, path: str = "./chroma_data", collection_prefix: str = "rag"):
        self._path = path
        self._prefix = collection_prefix
        self._client = None
        self._collections: Dict[str, Any] = {}

    def _col(self, name: str) -> str:
        return f"{self._prefix}_{name}"

    def _get_client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self._path)
        return self._client

    def _get_collection(self, name: str):
        col_name = self._col(name)
        if col_name not in self._collections:
            client = self._get_client()
            self._collections[col_name] = client.get_or_create_collection(
                name=col_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[col_name]

    async def ensure_collections(self, vector_size: Optional[int] = None):
        for name in COLLECTIONS:
            self._get_collection(name)
        logger.info("Chroma collections ready")

    async def upsert(self, collection: str, chunks: List[IndexedChunk]):
        if not chunks:
            return
        col = self._get_collection(collection)
        ids, embeddings, documents, metadatas = [], [], [], []
        for chunk in chunks:
            if not chunk.embedding:
                continue
            ids.append(chunk.id)
            embeddings.append(chunk.embedding)
            documents.append(chunk.metadata.content)
            meta = chunk.metadata.model_dump()
            meta.pop("content", None)
            # Chroma requires flat string/int/float/bool metadata
            flat = {k: str(v) if isinstance(v, list) else v for k, v in meta.items()}
            metadatas.append(flat)
        if ids:
            col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    async def search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
        alpha: float = 0.7,
    ) -> List[SearchResult]:
        col = self._get_collection(collection)
        where = {k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                 for k, v in (filter or {}).items()} or None
        results = col.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where,
            include=["metadatas", "distances", "documents"],
        )
        out = []
        for i, doc_id in enumerate(results["ids"][0]):
            score = 1.0 - (results["distances"][0][i] if results["distances"] else 0)
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            meta["content"] = results["documents"][0][i] if results["documents"] else ""
            out.append(SearchResult(id=doc_id, score=score, metadata=meta))
        return out

    async def delete_by_filter(self, collection: str, filter: Dict[str, Any]):
        col = self._get_collection(collection)
        where = {k: str(v) if not isinstance(v, (str, int, float, bool)) else v
                 for k, v in filter.items()} or None
        if where:
            results = col.get(where=where)
            if results["ids"]:
                col.delete(ids=results["ids"])

    async def get_stats(self) -> Dict[str, Any]:
        stats = {}
        for name in COLLECTIONS:
            try:
                col = self._get_collection(name)
                stats[name] = col.count()
            except Exception:
                stats[name] = 0
        return stats

    async def delete_repo(self, repo_id: str):
        for collection in COLLECTIONS:
            await self.delete_by_filter(collection, {"repo_id": repo_id})
