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

    reranker_model = config.get("retrieval", {}).get("reranker_model")
    search = HybridSearch(
        vector_store=store,
        embedder=embedder,
        alpha=config["retrieval"]["hybrid_alpha"],
    )

    # Inject core components into REST API module
    api_module.search_engine = search
    api_module.vector_store = store
    api_module.query_router = QueryRouter()
    api_module.reranker = Reranker(
        model_name=reranker_model,
        top_k=config["retrieval"].get("rerank_top_k", 10),
    )

    # Initialize graph store
    try:
        from graph.graph_store import GraphStore
        cache_path = config.get("cache", {}).get("db_path", ".rag_cache.db")
        graph_db = cache_path.replace(".db", "_graph.db")
        graph_store = GraphStore(graph_db)
        api_module.graph_store = graph_store
        logger.info("Graph store initialized")
    except Exception as e:
        logger.warning(f"Graph store not available: {e}")

    # Initialize diff analyzer
    try:
        from knowledge.diff_analyzer import DiffAnalyzer
        diff_analyzer = DiffAnalyzer(config.get("knowledge", {}), store, embedder)
        api_module.diff_analyzer = diff_analyzer
        logger.info("Diff analyzer initialized")
    except Exception as e:
        logger.warning(f"Diff analyzer not available: {e}")

    # Initialize query expander
    try:
        from retrieval.query_expander import QueryExpander
        api_module.query_expander = QueryExpander(config.get("knowledge", {}), query_cache=None)
        logger.info("Query expander initialized")
    except Exception as e:
        logger.warning(f"Query expander not available: {e}")

    # Initialize code reviewer
    try:
        from knowledge.code_reviewer import CodeReviewer
        reranker_inst = api_module.reranker
        api_module.code_reviewer = CodeReviewer(config.get("knowledge", {}), search, reranker_inst)
        logger.info("Code reviewer initialized")
    except Exception as e:
        logger.warning(f"Code reviewer not available: {e}")

    # Initialize analytics engine
    try:
        from analytics.complexity import ComplexityAnalyzer
        api_module.analytics_engine = ComplexityAnalyzer()
        logger.info("Analytics engine initialized")
    except Exception as e:
        logger.warning(f"Analytics not available: {e}")

    # Register webhook router
    try:
        from interface.webhook import router as webhook_router
        from interface.rest_api import app as rest_app
        rest_app.include_router(webhook_router)
        logger.info("Webhook router registered")
    except Exception as e:
        logger.warning(f"Webhook router not available: {e}")

    # Pre-build full BM25 index at startup (non-fatal if empty/unavailable)
    try:
        await search.build_full_bm25_index("code_chunks")
        logger.info("BM25 index pre-built at startup")
    except Exception as e:
        logger.warning(f"BM25 pre-build skipped (non-fatal): {e}")

    logger.info("RAG Engine server ready")
    yield
    logger.info("Server shutting down")


# Attach lifespan to the app
from interface.rest_api import app
app.router.lifespan_context = lifespan

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False, log_level="info")
