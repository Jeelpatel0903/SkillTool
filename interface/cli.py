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


@app.command()
def analyze(
    repo_id: str = typer.Option(..., "--repo-id"),
    repo_path: str = typer.Option(..., "--repo-path"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Save JSON report to file"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Analyze code quality, complexity, and tech debt for a repository."""
    from analytics.complexity import ComplexityAnalyzer
    from analytics.tech_debt import TechDebtScorer
    from analytics.hotspots import HotspotDetector
    from pathlib import Path

    console.print(f"[cyan]Analyzing {repo_path}...[/cyan]")
    analyzer = ComplexityAnalyzer()
    scorer = TechDebtScorer()
    detector = HotspotDetector()

    file_metrics = analyzer.analyze_repo(repo_path)
    if not file_metrics:
        console.print("[yellow]No analyzable files found.[/yellow]")
        return

    debt = scorer.score_repo(repo_id, file_metrics, repo_path)
    hotspots = detector.detect(repo_path, file_metrics, top_n=10)

    table = Table(title=f"Code Quality: {repo_id}", show_lines=True)
    table.add_column("File", style="green")
    table.add_column("Lang", width=10)
    table.add_column("Lines", justify="right")
    table.add_column("Functions", justify="right")
    table.add_column("Max CC", justify="right", style="red")
    table.add_column("Avg CC", justify="right")

    for fm in sorted(file_metrics, key=lambda f: f.max_complexity, reverse=True)[:20]:
        cc_style = "red" if fm.max_complexity > 10 else "green"
        table.add_row(
            Path(fm.file).name, fm.language, str(fm.total_lines),
            str(fm.function_count),
            f"[{cc_style}]{fm.max_complexity}[/{cc_style}]",
            f"{fm.avg_complexity:.1f}",
        )
    console.print(table)
    console.print(f"\n[bold]Tech Debt Score:[/bold] {debt.total_debt_score:.1f}/100 "
                  f"({debt.summary['high']} high, {debt.summary['medium']} medium, {debt.summary['low']} low)")

    if hotspots:
        hs_table = Table(title="Top Hotspots")
        hs_table.add_column("File", style="yellow")
        hs_table.add_column("Complexity", justify="right")
        hs_table.add_column("Changes", justify="right")
        hs_table.add_column("Score", justify="right", style="red")
        for h in hotspots[:5]:
            hs_table.add_row(Path(h.file).name, str(h.complexity_score),
                             str(h.change_frequency), str(h.hotspot_score))
        console.print(hs_table)

    if output:
        import json
        data = {
            "repo_id": repo_id,
            "debt_score": debt.total_debt_score,
            "debt_summary": debt.summary,
            "hotspots": [{"file": h.file, "score": h.hotspot_score} for h in hotspots],
        }
        Path(output).write_text(json.dumps(data, indent=2))
        console.print(f"[green]Report saved to {output}[/green]")


@app.command()
def diagram(
    repo_id: str = typer.Option(..., "--repo-id"),
    diagram_type: str = typer.Option("dependency", "--type", "-t",
                                     help="dependency | callgraph | architecture"),
    symbol: Optional[str] = typer.Option(None, "--symbol", "-s"),
    output: Optional[str] = typer.Option(None, "--output", "-o"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Generate a Mermaid diagram from the dependency graph."""
    from pathlib import Path
    cfg = _load_config(config)
    cache_path = cfg.get("cache", {}).get("db_path", ".rag_cache.db")
    graph_db = cache_path.replace(".db", "_graph.db")

    from graph.graph_store import GraphStore
    from visualization.diagram_generator import DiagramGenerator
    store = GraphStore(graph_db)
    gen = DiagramGenerator(store)
    mermaid = gen.generate(repo_id, diagram_type=diagram_type, symbol=symbol)

    if output:
        Path(output).write_text(mermaid)
        console.print(f"[green]Diagram written to {output}[/green]")
    else:
        console.print(mermaid)


@app.command()
def review(
    file: str = typer.Option(..., "--file", "-f", help="File to review"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """AI-powered code review for a specific file."""
    from pathlib import Path
    cfg = _load_config(config)
    fp = Path(file)
    if not fp.exists():
        console.print(f"[red]File not found: {file}[/red]")
        raise typer.Exit(1)
    code = fp.read_text(encoding="utf-8", errors="ignore")

    async def run():
        from knowledge.code_reviewer import CodeReviewer
        _, _, search, _ = _build_components(cfg)
        reviewer = CodeReviewer(cfg.get("knowledge", {}), search)
        result = await reviewer.review(code, str(fp), repo_id)
        console.print(result["review"])

    asyncio.run(run())


@app.command()
def summarize(
    repo_id: str = typer.Option(..., "--repo-id"),
    repo_path: str = typer.Option(..., "--repo-path"),
    max_chunks: int = typer.Option(200, "--max-chunks"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Generate AI summaries for all indexed code chunks and store them."""
    cfg = _load_config(config)

    async def run():
        from knowledge.summarizer import CodeSummarizer
        embedder, store, _, _ = _build_components(cfg)
        await store.ensure_collections(embedder.dimensions)

        all_chunks = await store.scroll_all("code_chunks") if hasattr(store, "scroll_all") else []
        repo_chunks = [c for c in all_chunks if c.get("repo_id") == repo_id][:max_chunks]

        if not repo_chunks:
            console.print(f"[yellow]No chunks found for repo: {repo_id}. Run ingest first.[/yellow]")
            return

        from ingestion.models import ChunkMetadata
        metas = []
        for c in repo_chunks:
            try:
                valid = {k: v for k, v in c.items() if k in ChunkMetadata.model_fields}
                metas.append(ChunkMetadata(**valid))
            except Exception:
                continue

        summarizer = CodeSummarizer(cfg.get("knowledge", {}), embedder, store)
        await summarizer.summarize_and_store(repo_id, metas)
        console.print(f"[green]Summarization complete for {len(metas)} chunks.[/green]")

    asyncio.run(run())


@app.command()
def watch(
    repo: str = typer.Option(..., "--repo", "-r", help="Path to repository to watch"),
    repo_id: str = typer.Option("", "--repo-id"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Watch a repository for file changes and auto-reindex on save."""
    cfg = _load_config(config)
    rid = repo_id or os.path.basename(os.path.abspath(repo))

    async def run():
        from utils.watcher import RepoWatcher
        embedder, store, _, cache = _build_components(cfg)
        await store.ensure_collections(embedder.dimensions)

        def pipeline_factory():
            from ingestion.pipeline import IngestionPipeline
            return IngestionPipeline(
                repo_id=rid, repo_path=repo,
                embedder=embedder, vector_store=store, cache=cache,
                chunk_size=cfg["ingestion"]["chunk_size"],
                chunk_overlap=cfg["ingestion"]["chunk_overlap"],
                batch_size=cfg["ingestion"]["batch_size"],
                max_workers=cfg["ingestion"]["max_workers"],
                exclude_patterns=cfg["ingestion"]["exclude_patterns"],
            )

        loop = asyncio.get_event_loop()
        watcher = RepoWatcher(rid, repo, pipeline_factory)
        watcher.start(loop)
        console.print(f"[green]Watching {repo} (repo-id: {rid}). Press Ctrl+C to stop.[/green]")
        try:
            while True:
                await asyncio.sleep(1)
        except (KeyboardInterrupt, asyncio.CancelledError):
            watcher.stop()
            console.print("\n[yellow]Watch stopped.[/yellow]")

    asyncio.run(run())


@app.command()
def report(
    repo_id: str = typer.Option(..., "--repo-id"),
    repo_path: str = typer.Option(..., "--repo-path"),
    output: Optional[str] = typer.Option(None, "--output", "-o"),
    format: str = typer.Option("markdown", "--format", help="markdown | json"),
    config: str = typer.Option("config.yaml", "--config", "-c"),
):
    """Generate a comprehensive codebase health report."""
    from pathlib import Path
    cfg = _load_config(config)
    cache_path = cfg.get("cache", {}).get("db_path", ".rag_cache.db")
    graph_db = cache_path.replace(".db", "_graph.db")

    async def run():
        from reports.health_report import HealthReportGenerator
        from graph.graph_store import GraphStore
        import json
        gs = GraphStore(graph_db)
        gen = HealthReportGenerator(graph_store=gs)
        report_obj = await gen.generate(repo_id, repo_path)
        content = report_obj.to_markdown() if format == "markdown" else json.dumps(report_obj.to_dict(), indent=2)
        if output:
            Path(output).write_text(content)
            console.print(f"[green]Report written to {output}[/green]")
        else:
            console.print(content)

    asyncio.run(run())
