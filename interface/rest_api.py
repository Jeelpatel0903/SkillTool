import asyncio
from typing import Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from interface.schemas import (
    QueryRequest, QueryResponse, IngestRequest, IngestResponse, StatusResponse
)
from retrieval.context_builder import build_rich_context
from retrieval.query_router import QueryRouter
from retrieval.reranker import Reranker
from utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(title="Codebase RAG Engine", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Injected at startup by server.py
search_engine = None
vector_store = None
query_router = QueryRouter()
reranker = Reranker()

_ingestion_status = {"status": "idle", "progress": None}


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/query", response_model=QueryResponse)
async def query_codebase(request: QueryRequest):
    if search_engine is None:
        raise HTTPException(503, "Search engine not initialized")

    query_type = query_router.classify(request.query)
    layer_filter = request.layer_filter or query_router.extract_layer_filter(request.query)
    collections = query_router.get_collections(query_type)

    filter_dict = {}
    if request.repo_id:
        filter_dict["repo_id"] = request.repo_id
    if layer_filter:
        filter_dict["layer"] = layer_filter
    if request.language_filter:
        filter_dict["language"] = request.language_filter
    if request.technology_filter:
        filter_dict["technology"] = request.technology_filter
    if not request.include_tests:
        filter_dict["is_test"] = False

    all_results = []
    for collection in collections:
        results = await search_engine.search(
            query=request.query,
            collection=collection,
            top_k=request.top_k,
            filter=filter_dict if filter_dict else None,
        )
        all_results.extend(results)

    all_results = reranker.rerank(request.query, all_results, request.top_k)
    rich = build_rich_context(all_results, max_tokens=request.context_max_tokens)

    return QueryResponse(
        query=request.query,
        context=rich["context"],
        chunks=rich["chunks"],
        tokens_used=rich["tokens_used"],
        query_type=query_type.value,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_codebase(request: IngestRequest, background_tasks: BackgroundTasks):
    if _ingestion_status["status"] == "running":
        raise HTTPException(409, "Ingestion already running")
    background_tasks.add_task(_run_ingestion, request)
    return IngestResponse(message="Ingestion started", status="started")


@app.get("/ingest/status")
async def ingest_status():
    return _ingestion_status


@app.get("/status", response_model=StatusResponse)
async def get_status():
    if vector_store is None:
        return StatusResponse(status="idle")
    stats = await vector_store.get_stats()
    return StatusResponse(
        status=_ingestion_status["status"],
        collections=stats,
        ingestion_progress=_ingestion_status.get("progress"),
    )


@app.get("/stats")
async def get_stats():
    if vector_store is None:
        return {}
    return await vector_store.get_stats()


@app.delete("/repo/{repo_id}")
async def delete_repo(repo_id: str):
    if vector_store is None:
        raise HTTPException(503, "Vector store not initialized")
    await vector_store.delete_repo(repo_id)
    return {"message": f"Repo {repo_id} deleted from index"}


async def _run_ingestion(request: IngestRequest):
    from ingestion.pipeline import IngestionPipeline
    from utils.cache import IndexCache
    import yaml, os

    _ingestion_status["status"] = "running"
    try:
        with open(os.getenv("RAG_CONFIG_PATH", "config.yaml")) as f:
            config = yaml.safe_load(f)

        cache = IndexCache(config.get("cache", {}).get("db_path", ".rag_cache.db"))
        pipeline = IngestionPipeline(
            repo_id=request.repo_id,
            repo_path=request.repo_path,
            embedder=search_engine._embedder,
            vector_store=vector_store,
            cache=cache,
            chunk_size=config["ingestion"]["chunk_size"],
            chunk_overlap=config["ingestion"]["chunk_overlap"],
            batch_size=config["ingestion"]["batch_size"],
            max_workers=config["ingestion"]["max_workers"],
            exclude_patterns=config["ingestion"]["exclude_patterns"],
        )
        stats = await pipeline.run(incremental=request.incremental)
        _ingestion_status["status"] = "completed"
        _ingestion_status["progress"] = stats
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        _ingestion_status["status"] = "failed"
        _ingestion_status["progress"] = {"error": str(e)}
