import time
from typing import Callable

from fastapi import Request
from fastapi.responses import PlainTextResponse

_m = {
    "query_total": 0,
    "query_errors": 0,
    "query_latency_sum": 0.0,
    "ingest_total": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "graph_queries": 0,
    "stream_requests": 0,
}


def inc(key: str, value: float = 1.0):
    _m[key] = _m.get(key, 0) + value


async def metrics_middleware(request: Request, call_next: Callable):
    start = time.perf_counter()
    try:
        response = await call_next(request)
        if request.url.path == "/query":
            inc("query_total")
            inc("query_latency_sum", time.perf_counter() - start)
        return response
    except Exception:
        inc("query_errors")
        raise


def get_metrics_response() -> PlainTextResponse:
    lines = [
        "# HELP rag_queries_total Total query requests",
        f'rag_queries_total {_m["query_total"]}',
        "# HELP rag_query_errors_total Query error count",
        f'rag_query_errors_total {_m["query_errors"]}',
        "# HELP rag_query_latency_seconds_sum Total query latency",
        f'rag_query_latency_seconds_sum {_m["query_latency_sum"]:.3f}',
        "# HELP rag_ingest_total Total ingestion runs",
        f'rag_ingest_total {_m["ingest_total"]}',
        "# HELP rag_cache_hits_total Query cache hits",
        f'rag_cache_hits_total {_m["cache_hits"]}',
        "# HELP rag_cache_misses_total Query cache misses",
        f'rag_cache_misses_total {_m["cache_misses"]}',
        "# HELP rag_graph_queries_total Graph traversal queries",
        f'rag_graph_queries_total {_m["graph_queries"]}',
        "# HELP rag_stream_requests_total Streaming query requests",
        f'rag_stream_requests_total {_m["stream_requests"]}',
    ]
    return PlainTextResponse("\n".join(lines), media_type="text/plain; version=0.0.4")
