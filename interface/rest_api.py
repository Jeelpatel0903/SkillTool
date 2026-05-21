import asyncio
import json
import os
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from interface.auth import verify_api_key
from interface.metrics import get_metrics_response, inc, metrics_middleware
from interface.rate_limiter import RateLimiter
from interface.schemas import (
    AnalyticsResponse, ChunkResult, DiagramResponse, FileMetricsSchema,
    FunctionMetricsSchema, HealthReportResponse, IngestRequest, IngestResponse,
    QueryRequest, QueryResponse, ReviewRequest, ReviewResponse, StatusResponse,
    TechDebtItemSchema, WatchRequest, WatchStatusResponse,
)
from retrieval.context_builder import build_rich_context
from retrieval.query_router import QueryRouter
from retrieval.reranker import Reranker
from utils.logger import get_logger
from utils.query_cache import QueryCache

logger = get_logger(__name__)

app = FastAPI(title="Codebase RAG Engine", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.middleware("http")(metrics_middleware)

# Injected at startup by server.py
search_engine = None
vector_store = None
graph_store = None
diff_analyzer = None
query_expander = None
code_reviewer = None
analytics_engine = None
query_router = QueryRouter()
reranker = Reranker()
query_cache = QueryCache()
rate_limiter = RateLimiter(requests_per_minute=60)

_ingestion_status = {"status": "idle", "progress": None}


# ---------------------------------------------------------------------------
# Health + Metrics
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/metrics")
async def metrics():
    return get_metrics_response()


# ---------------------------------------------------------------------------
# Query endpoints
# ---------------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query_codebase(request: Request, body: QueryRequest):
    rate_limiter.check(rate_limiter.get_client_id(request))

    if search_engine is None:
        raise HTTPException(503, "Search engine not initialized")

    # Cache lookup
    cached = query_cache.get(body.query)
    if cached:
        inc("cache_hits")
        return QueryResponse(**cached)
    inc("cache_misses")

    query_type = query_router.classify(body.query)
    layer_filter = body.layer_filter or query_router.extract_layer_filter(body.query)
    collections = query_router.get_collections(query_type)

    filter_dict = {}
    if body.repo_id:
        filter_dict["repo_id"] = body.repo_id
    if layer_filter:
        filter_dict["layer"] = layer_filter
    if body.language_filter:
        filter_dict["language"] = body.language_filter
    if body.technology_filter:
        filter_dict["technology"] = body.technology_filter
    if not body.include_tests:
        filter_dict["is_test"] = False

    # Optionally expand query with semantic variations
    queries = [body.query]
    if body.expand_query and query_expander:
        queries = await query_expander.expand(body.query)

    all_results = []
    seen_ids: set = set()
    for q in queries:
        for collection in collections:
            results = await search_engine.search(
                query=q, collection=collection,
                top_k=body.top_k, filter=filter_dict or None,
            )
            for r in results:
                if id(r) not in seen_ids:
                    seen_ids.add(id(r))
                    all_results.append(r)

    all_results = reranker.rerank(body.query, all_results, body.top_k)
    rich = build_rich_context(all_results, max_tokens=body.context_max_tokens)

    response = QueryResponse(
        query=body.query,
        context=rich["context"],
        chunks=rich["chunks"],
        tokens_used=rich["tokens_used"],
        query_type=query_type.value,
        expanded_queries=queries if len(queries) > 1 else [],
    )
    # Cache result
    try:
        query_cache.set(body.query, response.model_dump())
    except Exception:
        pass

    return response


@app.post("/query-stream", dependencies=[Depends(verify_api_key)])
async def query_stream(request: Request, body: QueryRequest):
    """Server-Sent Events streaming query — yields chunks as they arrive."""
    rate_limiter.check(rate_limiter.get_client_id(request))
    inc("stream_requests")

    if search_engine is None:
        raise HTTPException(503, "Search engine not initialized")

    filter_dict = {}
    if body.repo_id:
        filter_dict["repo_id"] = body.repo_id
    if not body.include_tests:
        filter_dict["is_test"] = False

    async def event_generator():
        count = 0
        async for result in search_engine.search_stream(
            query=body.query,
            collection="code_chunks",
            top_k=body.top_k,
            filter=filter_dict or None,
        ):
            data = {
                "file": result.metadata.get("file", ""),
                "name": result.metadata.get("name", ""),
                "layer": result.metadata.get("layer", ""),
                "score": round(result.score, 4),
                "content": result.metadata.get("content", "")[:500],
            }
            yield f"data: {json.dumps(data)}\n\n"
            count += 1
        yield f"data: {{\"done\": true, \"count\": {count}}}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Ingestion endpoints
# ---------------------------------------------------------------------------

@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_codebase(body: IngestRequest, background_tasks: BackgroundTasks):
    if _ingestion_status["status"] == "running":
        raise HTTPException(409, "Ingestion already running")
    _ingestion_status["status"] = "running"
    inc("ingest_total")
    background_tasks.add_task(_run_ingestion, body)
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
    base = {}
    if vector_store:
        base["collections"] = await vector_store.get_stats()
    base["query_cache"] = query_cache.get_stats()
    return base


@app.delete("/repo/{repo_id}", dependencies=[Depends(verify_api_key)])
async def delete_repo(repo_id: str):
    if vector_store is None:
        raise HTTPException(503, "Vector store not initialized")
    await vector_store.delete_repo(repo_id)
    if graph_store:
        graph_store.delete_repo(repo_id)
    query_cache.invalidate()
    return {"message": f"Repo {repo_id} deleted"}


# ---------------------------------------------------------------------------
# Graph endpoints
# ---------------------------------------------------------------------------

@app.get("/graph/callers/{symbol}", dependencies=[Depends(verify_api_key)])
async def get_callers(symbol: str, repo_id: str = "", depth: int = 2):
    inc("graph_queries")
    if graph_store is None:
        raise HTTPException(503, "Graph store not initialized")
    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(graph_store)
    callers = traversal.find_callers(symbol, repo_id, depth)
    return {"symbol": symbol, "callers": callers, "count": len(callers)}


@app.get("/graph/dependencies/{symbol}", dependencies=[Depends(verify_api_key)])
async def get_dependencies(symbol: str, repo_id: str = "", depth: int = 2):
    inc("graph_queries")
    if graph_store is None:
        raise HTTPException(503, "Graph store not initialized")
    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(graph_store)
    deps = traversal.find_dependencies(symbol, repo_id, depth)
    return {"symbol": symbol, "dependencies": deps, "count": len(deps)}


@app.get("/graph/impact/{symbol}", dependencies=[Depends(verify_api_key)])
async def get_impact(symbol: str, repo_id: str = ""):
    inc("graph_queries")
    if graph_store is None:
        raise HTTPException(503, "Graph store not initialized")
    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(graph_store)
    impact = traversal.get_impact_set(symbol, repo_id)
    return {"symbol": symbol, "impact_set": impact, "count": len(impact)}


# ---------------------------------------------------------------------------
# Diff / git analysis endpoints
# ---------------------------------------------------------------------------

@app.post("/diff/explain", dependencies=[Depends(verify_api_key)])
async def explain_diff(body: dict):
    if diff_analyzer is None:
        raise HTTPException(503, "Diff analyzer not initialized")
    repo_path = body.get("repo_path", "")
    repo_id = body.get("repo_id", "")
    base = body.get("base", "HEAD~1")
    head = body.get("head", "HEAD")
    explanation = await diff_analyzer.explain_diff(repo_path, repo_id, base, head)
    return {"explanation": explanation, "base": base, "head": head}


@app.post("/diff/summary", dependencies=[Depends(verify_api_key)])
async def diff_summary(body: dict):
    if diff_analyzer is None:
        raise HTTPException(503, "Diff analyzer not initialized")
    repo_path = body.get("repo_path", "")
    base = body.get("base", "HEAD~1")
    summary = await diff_analyzer.summarize_diff(repo_path, base)
    return {"summary": summary}


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Analytics endpoints
# ---------------------------------------------------------------------------

@app.get("/analytics/{repo_id}", response_model=AnalyticsResponse, dependencies=[Depends(verify_api_key)])
async def get_analytics(repo_id: str, repo_path: str, file_path: Optional[str] = None):
    try:
        from analytics.complexity import ComplexityAnalyzer
        from analytics.tech_debt import TechDebtScorer
        from analytics.hotspots import HotspotDetector
        analyzer = ComplexityAnalyzer()
        scorer = TechDebtScorer()
        detector = HotspotDetector()

        if file_path:
            from pathlib import Path
            fm = analyzer.analyze_file(Path(file_path))
            file_metrics = [fm] if fm else []
        else:
            file_metrics = analyzer.analyze_repo(repo_path)

        debt = scorer.score_repo(repo_id, file_metrics, repo_path)
        hotspots = detector.detect(repo_path, file_metrics, top_n=10)
        top_complex = sorted(file_metrics, key=lambda f: f.max_complexity, reverse=True)[:5]

        return AnalyticsResponse(
            repo_id=repo_id,
            files_analyzed=len(file_metrics),
            debt_score=debt.total_debt_score,
            debt_summary=debt.summary,
            hotspots=[{"file": h.file, "score": h.hotspot_score, "complexity": h.complexity_score,
                       "changes": h.change_frequency} for h in hotspots],
            top_complex_files=[
                FileMetricsSchema(
                    file=f.file, language=f.language, total_lines=f.total_lines,
                    function_count=f.function_count, avg_complexity=f.avg_complexity,
                    max_complexity=f.max_complexity,
                    functions=[FunctionMetricsSchema(
                        name=fn.name, start_line=fn.start_line, end_line=fn.end_line,
                        cyclomatic_complexity=fn.cyclomatic_complexity,
                        nesting_depth=fn.nesting_depth, line_count=fn.line_count,
                        cognitive_complexity=fn.cognitive_complexity,
                    ) for fn in f.functions[:5]],
                ) for f in top_complex
            ],
            debt_items=[TechDebtItemSchema(**vars(i)) for i in debt.items[:50]],
        )
    except Exception as e:
        logger.error(f"Analytics failed: {e}")
        raise HTTPException(500, f"Analytics error: {e}")


# ---------------------------------------------------------------------------
# Diagram endpoints
# ---------------------------------------------------------------------------

@app.get("/diagram/{repo_id}", response_model=DiagramResponse, dependencies=[Depends(verify_api_key)])
async def get_diagram(
    repo_id: str,
    diagram_type: str = "dependency",
    symbol: Optional[str] = None,
    max_nodes: int = 50,
):
    if graph_store is None:
        raise HTTPException(503, "Graph store not initialized")
    from visualization.diagram_generator import DiagramGenerator
    gen = DiagramGenerator(graph_store)
    mermaid = gen.generate(repo_id, diagram_type=diagram_type, symbol=symbol, max_nodes=max_nodes)
    return DiagramResponse(repo_id=repo_id, diagram_type=diagram_type, mermaid=mermaid)


# ---------------------------------------------------------------------------
# Code review endpoints
# ---------------------------------------------------------------------------

@app.post("/review", response_model=ReviewResponse, dependencies=[Depends(verify_api_key)])
async def review_code(body: ReviewRequest):
    if code_reviewer is None:
        raise HTTPException(503, "Code reviewer not initialized. Ensure ANTHROPIC_API_KEY is set.")
    result = await code_reviewer.review(
        code_content=body.code_content, file_path=body.file_path,
        repo_id=body.repo_id, language=body.language,
    )
    return ReviewResponse(**result)


# ---------------------------------------------------------------------------
# Watch mode endpoints
# ---------------------------------------------------------------------------

@app.post("/watch/start", dependencies=[Depends(verify_api_key)])
async def watch_start(body: WatchRequest):
    from utils.watcher import RepoWatcher, register_watcher, get_watcher
    if get_watcher(body.repo_id):
        return {"message": f"Already watching {body.repo_id}"}

    def pipeline_factory():
        import yaml
        from ingestion.pipeline import IngestionPipeline
        from utils.cache import IndexCache
        with open(os.getenv("RAG_CONFIG_PATH", "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        cache = IndexCache(cfg.get("cache", {}).get("db_path", ".rag_cache.db"))
        return IngestionPipeline(
            repo_id=body.repo_id, repo_path=body.repo_path,
            embedder=search_engine._embedder, vector_store=vector_store, cache=cache,
            chunk_size=cfg["ingestion"]["chunk_size"],
            chunk_overlap=cfg["ingestion"]["chunk_overlap"],
            batch_size=cfg["ingestion"]["batch_size"],
            max_workers=cfg["ingestion"]["max_workers"],
            exclude_patterns=cfg["ingestion"]["exclude_patterns"],
        )

    loop = asyncio.get_event_loop()
    watcher = RepoWatcher(body.repo_id, body.repo_path, pipeline_factory)
    watcher.start(loop)
    register_watcher(body.repo_id, watcher)
    return {"message": f"Started watching {body.repo_id} at {body.repo_path}"}


@app.post("/watch/stop", dependencies=[Depends(verify_api_key)])
async def watch_stop(body: WatchRequest):
    from utils.watcher import stop_watcher, get_watcher
    if not get_watcher(body.repo_id):
        raise HTTPException(404, f"Not currently watching {body.repo_id}")
    stop_watcher(body.repo_id)
    return {"message": f"Stopped watching {body.repo_id}"}


@app.get("/watch/status", response_model=WatchStatusResponse)
async def watch_status():
    from utils.watcher import list_watching
    return WatchStatusResponse(watching=list_watching())


# ---------------------------------------------------------------------------
# Health report endpoints
# ---------------------------------------------------------------------------

@app.get("/report/{repo_id}", response_model=HealthReportResponse, dependencies=[Depends(verify_api_key)])
async def get_health_report(repo_id: str, repo_path: str, format: str = "markdown"):
    from reports.health_report import HealthReportGenerator
    gen = HealthReportGenerator(graph_store=graph_store, vector_store=vector_store)
    report = await gen.generate(repo_id, repo_path)
    content = report.to_markdown() if format != "json" else json.dumps(report.to_dict(), indent=2)
    return HealthReportResponse(
        repo_id=repo_id, generated_at=report.generated_at,
        format=format, content=content,
    )


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

async def _run_ingestion(body: IngestRequest):
    import yaml
    try:
        with open(os.getenv("RAG_CONFIG_PATH", "config.yaml")) as f:
            config = yaml.safe_load(f)

        from ingestion.pipeline import IngestionPipeline
        from utils.cache import IndexCache

        cache = IndexCache(config.get("cache", {}).get("db_path", ".rag_cache.db"))
        pipeline = IngestionPipeline(
            repo_id=body.repo_id,
            repo_path=body.repo_path,
            embedder=search_engine._embedder,
            vector_store=vector_store,
            cache=cache,
            chunk_size=config["ingestion"]["chunk_size"],
            chunk_overlap=config["ingestion"]["chunk_overlap"],
            batch_size=config["ingestion"]["batch_size"],
            max_workers=config["ingestion"]["max_workers"],
            exclude_patterns=config["ingestion"]["exclude_patterns"],
            graph_store=graph_store,
            deduplicate=config["ingestion"].get("deduplicate", False),
            dedup_threshold=config["ingestion"].get("dedup_threshold", 0.98),
        )
        stats = await pipeline.run(incremental=body.incremental)
        # Invalidate BM25 and query cache after re-index
        if search_engine:
            search_engine.invalidate_bm25()
        query_cache.invalidate()
        _ingestion_status["status"] = "completed"
        _ingestion_status["progress"] = stats
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        _ingestion_status["status"] = "failed"
        _ingestion_status["progress"] = {"error": str(e)}
