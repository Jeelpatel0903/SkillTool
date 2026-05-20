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
_graph_store = None
_diff_analyzer = None


def _get_search() -> HybridSearch:
    if _search is None:
        raise RuntimeError("MCP server not initialized. Run init_mcp() first.")
    return _search


async def _init(config_path: str = "config.yaml"):
    global _search, _config, _graph_store, _diff_analyzer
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

    # Initialize graph store
    try:
        from graph.graph_store import GraphStore
        cache_path = _config.get("cache", {}).get("db_path", ".rag_cache.db")
        graph_db = cache_path.replace(".db", "_graph.db")
        _graph_store = GraphStore(graph_db)
        logger.info("Graph store initialized")
    except Exception as e:
        logger.warning(f"Graph store not available: {e}")

    # Initialize diff analyzer
    try:
        from knowledge.diff_analyzer import DiffAnalyzer
        _diff_analyzer = DiffAnalyzer(_config.get("knowledge", {}), store, embedder)
        logger.info("Diff analyzer initialized")
    except Exception as e:
        logger.warning(f"Diff analyzer not available: {e}")

    # Pre-build BM25 index
    try:
        await _search.build_full_bm25_index("code_chunks")
    except Exception as e:
        logger.warning(f"BM25 pre-build failed (non-fatal): {e}")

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


@mcp.tool()
async def find_callers(
    symbol: str,
    repo_id: str = "",
    depth: int = 2,
) -> str:
    """Find all functions, classes, or modules that call or import a given symbol.

    Args:
        symbol: Function/class/module name to find callers of
        repo_id: Optional — limit to a specific repo
        depth: How many hops to traverse (default 2)
    """
    if _graph_store is None:
        return "Graph store not initialized. Re-index the codebase first."

    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(_graph_store)
    callers = traversal.find_callers(symbol, repo_id, depth)

    if not callers:
        return f"No callers found for '{symbol}'. The symbol may not be indexed yet."

    lines = [f"Callers of '{symbol}' (depth={depth}):"]
    for i, caller in enumerate(callers, 1):
        lines.append(f"  {i}. {caller}")
    return "\n".join(lines)


@mcp.tool()
async def find_dependencies(
    symbol: str,
    repo_id: str = "",
    depth: int = 2,
) -> str:
    """Find everything a function or class depends on (imports, calls, inheritance).

    Args:
        symbol: Function/class/module name to find dependencies of
        repo_id: Optional — limit to a specific repo
        depth: How many hops to traverse (default 2)
    """
    if _graph_store is None:
        return "Graph store not initialized. Re-index the codebase first."

    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(_graph_store)
    deps = traversal.find_dependencies(symbol, repo_id, depth)

    if not deps:
        return f"No dependencies found for '{symbol}'. The symbol may not be indexed yet."

    lines = [f"Dependencies of '{symbol}' (depth={depth}):"]
    for i, dep in enumerate(deps, 1):
        lines.append(f"  {i}. {dep}")
    return "\n".join(lines)


@mcp.tool()
async def get_impact_analysis(
    symbol: str,
    repo_id: str = "",
) -> str:
    """What breaks if this symbol changes? Returns all impacted files and functions.

    Args:
        symbol: Function/class/module name to analyze impact for
        repo_id: Optional — limit to a specific repo
    """
    if _graph_store is None:
        return "Graph store not initialized. Re-index the codebase first."

    from graph.traversal import GraphTraversal
    traversal = GraphTraversal(_graph_store)
    impact = traversal.get_impact_set(symbol, repo_id)

    if not impact:
        return f"No impact found for '{symbol}'. The symbol may not be referenced anywhere."

    lines = [f"Impact analysis for '{symbol}' — {len(impact)} affected symbols:"]
    for i, affected in enumerate(impact, 1):
        lines.append(f"  {i}. {affected}")
    lines.append(f"\nChanging '{symbol}' could affect {len(impact)} callers/dependents.")
    return "\n".join(lines)


@mcp.tool()
async def find_similar_code(
    code_snippet: str,
    repo_id: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """Find code similar to the given snippet — detects duplication or reusable patterns.

    Args:
        code_snippet: Code snippet to find similar implementations for
        repo_id: Optional — limit to a specific repo
        top_k: Number of similar results (default 5)
    """
    search = _get_search()
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id
    filter_dict["is_test"] = False

    results = await search.search(
        query=code_snippet,
        collection="code_chunks",
        top_k=top_k,
        filter=filter_dict,
    )
    results = _reranker.rerank(code_snippet, results, top_k)
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)

    if not context:
        return "No similar code found."
    return f"Found {len(results)} similar code sections:\n\n{context}"


@mcp.tool()
async def explain_recent_changes(
    repo_id: str,
    repo_path: str,
    base: str = "HEAD~1",
    head: str = "HEAD",
) -> str:
    """Explain what changed between two git commits in plain English.

    Args:
        repo_id: Repository identifier
        repo_path: Local path to the git repository
        base: Base commit/ref (default HEAD~1)
        head: Head commit/ref (default HEAD)
    """
    if _diff_analyzer is None:
        return "Diff analyzer not initialized. Check ANTHROPIC_API_KEY is set."

    try:
        explanation = await _diff_analyzer.explain_diff(repo_path, repo_id, base, head)
        return explanation
    except Exception as e:
        return f"Failed to explain diff: {e}"


@mcp.tool()
async def find_definition(
    symbol: str,
    repo_id: Optional[str] = None,
) -> str:
    """Find where a function, class, or interface is defined in the codebase.

    Args:
        symbol: Function/class/interface name to find the definition of
        repo_id: Optional — limit to a specific repo
    """
    search = _get_search()
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id

    # Search specifically for the symbol name in code chunks
    results = await search.search(
        query=f"definition of {symbol} function class interface",
        collection="code_chunks",
        top_k=5,
        filter=filter_dict or None,
    )

    # Prefer results where the chunk name matches the symbol
    exact_matches = [r for r in results if r.metadata.get("name", "").lower() == symbol.lower()]
    if exact_matches:
        results = exact_matches

    results = _reranker.rerank(f"definition {symbol}", results, 5)
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(results, max_tokens)

    if not context:
        return f"Definition of '{symbol}' not found. Make sure the codebase is indexed."
    return f"Definition of '{symbol}':\n\n{context}"


@mcp.tool()
async def suggest_related_code(
    query: str,
    repo_id: Optional[str] = None,
) -> str:
    """Given a description of what you want to implement, find related patterns,
    conventions, and examples to follow from the existing codebase.

    Args:
        query: Description of what you want to implement
        repo_id: Optional — limit to a specific repo
    """
    search = _get_search()
    filter_dict = {}
    if repo_id:
        filter_dict["repo_id"] = repo_id
    filter_dict["is_test"] = False

    # Search both code chunks and pattern catalog
    code_results = await search.search(
        query=query,
        collection="code_chunks",
        top_k=6,
        filter=filter_dict,
    )
    pattern_results = await search.search(
        query=query,
        collection="pattern_catalog",
        top_k=3,
        filter={"repo_id": repo_id} if repo_id else None,
    )

    all_results = _reranker.rerank(query, code_results + pattern_results, 8)
    max_tokens = _config.get("retrieval", {}).get("context_max_tokens", 3000)
    context = build_context(all_results, max_tokens)

    if not context:
        return "No related code found. Try a more specific description."

    lines = [
        f"Related code and patterns for: '{query}'",
        f"Found {len(all_results)} relevant examples:\n",
        context,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    config_path = os.getenv("RAG_CONFIG_PATH", "config.yaml")
    asyncio.run(_init(config_path))
    mcp.run(transport="stdio")
