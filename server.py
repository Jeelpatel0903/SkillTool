"""FastAPI server entry point with lifespan initialization."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

import yaml
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI

from embeddings import get_embedder
from vectordb import get_vector_store
from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import Reranker
from retrieval.query_router import QueryRouter
from retrieval.context_builder import build_rich_context
from utils.logger import get_logger
import interface.rest_api as api_module

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    config_path = os.getenv("RAG_CONFIG_PATH", "config.yaml")
    logger.info(f"Loading config from: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    embedder = get_embedder(config["embeddings"])
    store = get_vector_store(config["vectordb"], embedder.dimensions)
    await store.ensure_collections(embedder.dimensions)

    search = HybridSearch(
        vector_store=store,
        embedder=embedder,
        alpha=config["retrieval"]["hybrid_alpha"],
    )

    # Inject into REST API module
    api_module.search_engine = search
    api_module.vector_store = store
    api_module.query_router = QueryRouter()
    api_module.reranker = Reranker(config["retrieval"].get("rerank_top_k", 10))

    logger.info("RAG Engine server ready")
    yield
    logger.info("Server shutting down")


# Attach lifespan to the app
from interface.rest_api import app
app.router.lifespan_context = lifespan

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False, log_level="info")
