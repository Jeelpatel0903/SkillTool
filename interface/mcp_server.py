"""MCP Server for Codebase RAG Engine — connect to Claude/Cursor via stdio."""
import asyncio
import os
import sys
from typing import Optional

import yaml
from fastmcp import FastMCP

from embeddings import get_embedder
from retrieval.context_builder import build_context
from retrieval.hybrid_search import HybridSearch
from retrieval.query_router import QueryRouter
from retrieval.reranker import Reranker
from vectordb import get_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

mcp = FastMCP("Codebase RAG Engine")

_search: Optional[HybridSearch] = None
_reranker = Reranker()
_router = QueryRouter()
_config: dict = {}


def _get_search() -> HybridSearch:
    if _search is None:
        raise RuntimeError("MCP server not initialized. Run init_mcp() first.")
    return _search


async def _init(config_path: str = "config.yaml"):
    global _search, _config
    with open(config_path) as f:
        _config = yaml.safe_load(f)

    embedder = get_embedder(_config["embeddings"])
    store = get_vector_store(_config["vectordb"], embedder.dimensions)
    await store.ensure_collections(embedder.dimensions)
    _search = HybridSearch(
        vector_store=store,
        embedder=embedder,
        alpha=_config["retrieval"]["hybrid_alpha"],
    )
    logger.info("MCP server initialized")


@mcp.tool()
async def search_codebase(
    query: str,
    repo_id: Optional[str] = None,
    layer: Optional[str] = None,
    language: Optional[str] = None,
    top_k: int = 10,
    include_tests: bool = False,
) -> str:
    """Search the codebase for relevant code, patterns, and architecture.

    Args:
        query: Natural language description of what you're looking for
        repo_id: Optional — limit search to a specific repo
        layer: Filter by layer (controller/service/repository/model/etc.)
        language: Filter by language (python/csharp/typescript/etc.)
        top_k: Number of results (default 10)
        include_tests: Include test files in results (default False)
    """
    search = _get_search()
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id
    if layer:
        filter_dict["layer"] = layer
    if language:
        filter_dict["language"] = language
    if not include_tests:
        filter_dict["is_test"] = False

    results = await search.search(
        query=query,
        collection="code_chunks",
        top_k=top_k,
        filter=filter_dict or None,
    )
    results = _reranker.rerank(query, results, top_k)
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)

    if not context:
        return "No relevant code found for this query."
    return f"Found {len(results)} relevant chunks:\n\n{context}"


@mcp.tool()
async def get_conventions(
    topic: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> str:
    """Get codebase coding conventions, naming rules, and architecture guidelines.

    Args:
        topic: Optional topic (e.g., "naming", "error handling", "testing", "structure")
        repo_id: Optional — limit to a specific repo
    """
    search = _get_search()
    query = f"coding conventions {topic}" if topic else "coding conventions naming rules architecture guidelines"
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id

    results = await search.search(
        query=query,
        collection="knowledge_base",
        top_k=5,
        filter=filter_dict or None,
    )
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)
    return context or "No conventions extracted yet. Run: python main.py knowledge --repo-id <id>"


@mcp.tool()
async def get_pattern(
    pattern_name: str,
    repo_id: Optional[str] = None,
) -> str:
    """Get a canonical example of a design pattern from the codebase.

    Args:
        pattern_name: Pattern name (e.g., "repository", "factory", "singleton", "CQRS")
        repo_id: Optional — limit to a specific repo
    """
    search = _get_search()
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id

    results = await search.search(
        query=pattern_name,
        collection="pattern_catalog",
        top_k=5,
        filter=filter_dict or None,
    )
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)
    return context or f"Pattern '{pattern_name}' not found. Run knowledge extraction first."


@mcp.tool()
async def get_layer_context(
    layer: str,
    repo_id: Optional[str] = None,
) -> str:
    """Get representative code from a specific architectural layer.

    Args:
        layer: Layer name (controller/service/repository/model/middleware/util)
        repo_id: Optional — limit to a specific repo
    """
    search = _get_search()
    filter_dict = {"layer": layer}
    if repo_id:
        filter_dict["repo_id"] = repo_id

    results = await search.search(
        query=f"{layer} layer examples",
        collection="code_chunks",
        top_k=8,
        filter=filter_dict,
    )
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)
    return context or f"No code found in '{layer}' layer."


if __name__ == "__main__":
    config_path = os.getenv("RAG_CONFIG_PATH", "config.yaml")
    asyncio.run(_init(config_path))
    mcp.run(transport="stdio")
