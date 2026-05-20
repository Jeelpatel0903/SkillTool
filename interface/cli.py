import asyncio
import os
import sys
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

console = Console()
app = typer.Typer(name="rag", help="Codebase RAG Engine CLI", add_completion=False)


def _load_config(config_path: str) -> dict:
    path = os.getenv("RAG_CONFIG_PATH", config_path)
    if not os.path.exists(path):
        console.print(f"[red]Config not found: {path}[/red]")
        raise typer.Exit(1)
    with open(path) as f:
        return yaml.safe_load(f)


def _build_components(config: dict):
    from embeddings import get_embedder
    from vectordb import get_vector_store
    from retrieval.hybrid_search import HybridSearch
    from utils.cache import IndexCache

    embedder = get_embedder(config["embeddings"])
    store = get_vector_store(config["vectordb"], embedder.dimensions)
    search = HybridSearch(
        vector_store=store,
        embedder=embedder,
        alpha=config["retrieval"]["hybrid_alpha"],
    )
    cache = IndexCache(config.get("cache", {}).get("db_path", ".rag_cache.db"))
    return embedder, store, search, cache


@app.command()
def ingest(
    repo: str = typer.Option(..., "--repo", "-r", help="Path to repository"),
    repo_id: str = typer.Option("", "--repo-id", help="Repository ID (default: repo folder name)"),
    incremental: bool = typer.Option(True, "--incremental/--full", help="Only re-index changed files"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Ingest a codebase into the vector database."""
    cfg = _load_config(config)
    rid = repo_id or os.path.basename(os.path.abspath(repo))

    async def run():
        from ingestion.pipeline import IngestionPipeline
        embedder, store, _, cache = _build_components(cfg)
        await store.ensure_collections(embedder.dimensions)
        pipeline = IngestionPipeline(
            repo_id=rid,
            repo_path=repo,
            embedder=embedder,
            vector_store=store,
            cache=cache,
            chunk_size=cfg["ingestion"]["chunk_size"],
            chunk_overlap=cfg["ingestion"]["chunk_overlap"],
            batch_size=cfg["ingestion"]["batch_size"],
            max_workers=cfg["ingestion"]["max_workers"],
            exclude_patterns=cfg["ingestion"]["exclude_patterns"],
        )
        return await pipeline.run(incremental=incremental)

    asyncio.run(run())


@app.command()
def query(
    query_text: str = typer.Argument(..., help="Search query"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    layer: Optional[str] = typer.Option(None, "--layer", help="Filter: controller/service/repository/etc."),
    language: Optional[str] = typer.Option(None, "--language", help="Filter: python/csharp/typescript"),
    top_k: int = typer.Option(10, "--top-k", "-k"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Query the indexed codebase."""
    cfg = _load_config(config)

    async def run():
        from retrieval.context_builder import build_rich_context
        from retrieval.query_router import QueryRouter
        from retrieval.reranker import Reranker

        _, _, search, _ = _build_components(cfg)
        router = QueryRouter()
        reranker = Reranker()

        filter_dict = {}
        if repo_id:
            filter_dict["repo_id"] = repo_id
        if layer:
            filter_dict["layer"] = layer
        if language:
            filter_dict["language"] = language

        query_type = router.classify(query_text)
        collections = router.get_collections(query_type)

        all_results = []
        for col in collections:
            results = await search.search(
                query=query_text,
                collection=col,
                top_k=top_k,
                filter=filter_dict or None,
            )
            all_results.extend(results)

        all_results = reranker.rerank(query_text, all_results, top_k)
        rich = build_rich_context(all_results, max_tokens=cfg["retrieval"]["context_max_tokens"])

        # Print results table
        table = Table(title=f"Results for: {query_text}", show_lines=True)
        table.add_column("Score", style="cyan", width=6)
        table.add_column("File", style="green")
        table.add_column("Name", style="yellow")
        table.add_column("Layer", style="magenta", width=12)
        table.add_column("Lines", width=8)

        for chunk in rich["chunks"][:top_k]:
            table.add_row(
                f"{chunk['score']:.3f}",
                chunk["file"].split("/")[-1],
                chunk["name"],
                chunk["layer"],
                f"{chunk['start_line']}-{chunk['end_line']}",
            )
        console.print(table)
        console.print(f"\n[bold]Context ({rich['tokens_used']} tokens):[/bold]\n")
        console.print(rich["context"])

    asyncio.run(run())


@app.command()
def server(
    port: int = typer.Option(8000, "--port", "-p"),
    host: str = typer.Option("0.0.0.0", "--host"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Start the FastAPI REST server."""
    import uvicorn
    os.environ["RAG_CONFIG_PATH"] = config
    uvicorn.run("server:app", host=host, port=port, reload=False)


@app.command()
def mcp_cmd(
    config: str = typer.Option("config.yaml", "--config", "-c"),
    name: str = typer.Option("mcp", hidden=True),
):
    """Start the MCP server (stdio transport for Claude/Cursor)."""
    os.environ["RAG_CONFIG_PATH"] = config

    async def run():
        from interface.mcp_server import _init, mcp
        await _init(config)
        mcp.run(transport="stdio")

    asyncio.run(run())


@app.command()
def knowledge(
    repo_id: str = typer.Option(..., "--repo-id"),
    repo_path: str = typer.Option(..., "--repo-path"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Extract architecture, conventions, and patterns from a repo (one-time Claude API call)."""
    cfg = _load_config(config)

    async def run():
        from knowledge.extractor import KnowledgeExtractor
        embedder, store, _, _ = _build_components(cfg)
        await store.ensure_collections(embedder.dimensions)
        extractor = KnowledgeExtractor(cfg["knowledge"], embedder, store)
        await extractor.extract_and_store(repo_id, repo_path)
        console.print("[green]Knowledge extraction complete.[/green]")

    asyncio.run(run())


@app.command()
def status(
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Show index statistics."""
    cfg = _load_config(config)

    async def run():
        _, store, _, _ = _build_components(cfg)
        stats = await store.get_stats()
        table = Table(title="Index Statistics")
        table.add_column("Collection")
        table.add_column("Chunks", justify="right")
        for name, count in stats.items():
            table.add_row(name, str(count))
        console.print(table)

    asyncio.run(run())
