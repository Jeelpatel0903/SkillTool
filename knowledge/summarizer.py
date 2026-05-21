import asyncio
import os
import uuid
from typing import List, Optional

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

_SUMMARY_PROMPT = (
    "Summarize the following {language} code in 2-3 sentences. "
    "Focus on: what it does, its role in the system, key dependencies. "
    "Be precise and technical. No filler.\n\n"
    "```{language}\n{code}\n```"
)


class CodeSummarizer:
    def __init__(self, config: dict, embedder=None, vector_store=None):
        self._config = config
        self._embedder = embedder
        self._store = vector_store
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    async def summarize_chunk(self, meta) -> str:
        prompt = _SUMMARY_PROMPT.format(
            language=getattr(meta, "language", "unknown"),
            code=getattr(meta, "content", "")[:3000],
        )
        try:
            return await self._call_llm(prompt)
        except Exception as e:
            logger.warning(f"Summary failed for {getattr(meta, 'name', '?')}: {e}")
            return ""

    async def summarize_and_store(
        self, repo_id: str, chunks: list, collection: str = "summaries", batch_size: int = 5
    ):
        if not self._embedder or not self._store:
            logger.warning("Summarizer: embedder or vector_store not configured")
            return

        logger.info(f"Summarizing {len(chunks)} chunks for {repo_id}")
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            summaries = await asyncio.gather(
                *[self.summarize_chunk(m) for m in batch], return_exceptions=True
            )
            to_store = []
            for meta, summary in zip(batch, summaries):
                if isinstance(summary, Exception) or not summary:
                    continue
                enriched = f"SUMMARY: {summary}\n\n{getattr(meta, 'content', '')[:1000]}"
                try:
                    from ingestion.models import ChunkMetadata, IndexedChunk
                    embedding = await self._embedder.embed_one(enriched)
                    dumped = meta.model_dump()
                    dumped["content"] = enriched
                    dumped["name"] = f"{meta.name}__summary"
                    summary_meta = ChunkMetadata(**dumped)
                    to_store.append(IndexedChunk(
                        id=str(uuid.uuid4()), metadata=summary_meta, embedding=embedding,
                    ))
                except Exception as e:
                    logger.warning(f"Embedding failed for summary: {e}")
            if to_store:
                try:
                    await self._store.upsert(collection=collection, chunks=to_store)
                except Exception as e:
                    logger.warning(f"Store failed for summaries batch: {e}")
            logger.info(f"Summarized batch {i // batch_size + 1}: {len(to_store)} stored")

    async def get_summary(self, file_path: str, symbol_name: str, repo_id: str) -> Optional[str]:
        if not self._embedder or not self._store:
            return None
        try:
            query = f"summary of {symbol_name} in {file_path}"
            vec = await self._embedder.embed_one(query)
            results = await self._store.search(
                collection="summaries", query_vector=vec,
                top_k=3, filter={"repo_id": repo_id},
            )
            for r in results:
                name = r.metadata.get("name", "")
                if symbol_name in name:
                    content = r.metadata.get("content", "")
                    if "SUMMARY:" in content:
                        return content.split("SUMMARY:")[1].split("\n\n")[0].strip()
        except Exception as e:
            logger.warning(f"Summary retrieval failed: {e}")
        return None

    @with_retry(max_attempts=3, base_delay=1.0)
    async def _call_llm(self, prompt: str) -> str:
        api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        if not api_key:
            return ""
        client = self._get_client()
        msg = client.messages.create(
            model=self._config.get("summary_model", "claude-haiku-4-5-20251001"),
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
