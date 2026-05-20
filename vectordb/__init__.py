from .base_store import BaseVectorStore
from .qdrant_store import QdrantStore
from .chroma_store import ChromaStore


def get_vector_store(config: dict, embedder_dims: int) -> BaseVectorStore:
    provider = config.get("provider", "qdrant")
    if provider == "qdrant":
        import os
        cfg = config.get("qdrant", {})
        api_key = os.getenv(cfg.get("api_key_env", "QDRANT_API_KEY"), None) or None
        return QdrantStore(
            url=cfg.get("url", "http://localhost:6333"),
            api_key=api_key,
            collection_prefix=cfg.get("collection_prefix", "rag"),
            vector_size=embedder_dims,
        )
    elif provider == "chroma":
        cfg = config.get("chroma", {})
        return ChromaStore(
            path=cfg.get("path", "./chroma_data"),
            collection_prefix=cfg.get("collection_prefix", "rag"),
        )
    else:
        raise ValueError(f"Unknown vector store provider: {provider}")


__all__ = ["BaseVectorStore", "QdrantStore", "ChromaStore", "get_vector_store"]
