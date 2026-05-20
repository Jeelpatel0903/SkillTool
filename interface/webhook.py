import hashlib
import hmac
import os
from typing import Dict

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/webhooks", tags=["webhooks"])

# Last webhook event per repo (in-memory)
_webhook_log: Dict[str, dict] = {}


def _get_repo_path(repo_id: str, config: dict) -> str:
    """Look up repo path from config."""
    for repo in config.get("repos", []):
        if repo.get("id") == repo_id:
            return repo.get("path", "")
    return ""


@router.post("/github/{repo_id}")
async def github_webhook(
    repo_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """GitHub push event webhook — triggers incremental re-index."""
    secret = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    body = await request.body()

    if secret:
        sig_header = request.headers.get("X-Hub-Signature-256", "")
        expected_sig = "sha256=" + hmac.new(
            secret.encode(), body, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig_header, expected_sig):
            raise HTTPException(401, "Invalid GitHub webhook signature")

    payload = await request.json()
    ref = payload.get("ref", "")
    allowed_branches = ["refs/heads/main", "refs/heads/master"]

    _webhook_log[repo_id] = {
        "source": "github",
        "ref": ref,
        "commits": len(payload.get("commits", [])),
        "triggered": ref in allowed_branches,
    }

    if ref in allowed_branches:
        background_tasks.add_task(_trigger_ingest, repo_id)
        return {"message": f"Re-index triggered for {repo_id} (branch: {ref})"}
    return {"message": f"No action — branch {ref} not in watch list"}


@router.post("/gitlab/{repo_id}")
async def gitlab_webhook(
    repo_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """GitLab push event webhook — triggers incremental re-index."""
    token = request.headers.get("X-Gitlab-Token", "")
    expected = os.getenv("GITLAB_WEBHOOK_SECRET", "")
    if expected and token != expected:
        raise HTTPException(401, "Invalid GitLab webhook token")

    payload = await request.json()
    if payload.get("object_kind") == "push":
        ref = payload.get("ref", "")
        _webhook_log[repo_id] = {"source": "gitlab", "ref": ref, "triggered": True}
        background_tasks.add_task(_trigger_ingest, repo_id)
        return {"message": f"Re-index triggered for {repo_id}"}
    return {"message": "No action"}


@router.get("/status")
async def webhook_status():
    """Show last webhook event per repo."""
    return _webhook_log


async def _trigger_ingest(repo_id: str):
    """Background task: run incremental ingestion for a repo."""
    import yaml, sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    try:
        with open(os.getenv("RAG_CONFIG_PATH", "config.yaml")) as f:
            config = yaml.safe_load(f)

        repo_path = _get_repo_path(repo_id, config)
        if not repo_path:
            logger.warning(f"Webhook: repo_id '{repo_id}' not found in config")
            return

        from embeddings import get_embedder
        from vectordb import get_vector_store
        from ingestion.pipeline import IngestionPipeline
        from utils.cache import IndexCache

        embedder = get_embedder(config["embeddings"])
        store = get_vector_store(config["vectordb"], embedder.dimensions)
        cache = IndexCache(config.get("cache", {}).get("db_path", ".rag_cache.db"))

        pipeline = IngestionPipeline(
            repo_id=repo_id,
            repo_path=repo_path,
            embedder=embedder,
            vector_store=store,
            cache=cache,
            chunk_size=config["ingestion"]["chunk_size"],
            chunk_overlap=config["ingestion"]["chunk_overlap"],
            batch_size=config["ingestion"]["batch_size"],
            max_workers=config["ingestion"]["max_workers"],
            exclude_patterns=config["ingestion"]["exclude_patterns"],
        )
        await pipeline.run(incremental=True)
        logger.info(f"Webhook: incremental re-index complete for {repo_id}")
    except Exception as e:
        logger.error(f"Webhook ingest failed for {repo_id}: {e}")
