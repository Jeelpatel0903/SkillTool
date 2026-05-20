import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

from ingestion.models import CodeChunk, ChunkMetadata, IndexedChunk
from ingestion.scanner import scan_repo
from ingestion.parser import get_parser
from ingestion.chunker import chunk_file_output
from ingestion.metadata_extractor import extract_metadata
from utils.cache import IndexCache
from utils.logger import get_logger
from utils.progress import ProgressTracker, console

logger = get_logger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        repo_id: str,
        repo_path: str,
        embedder,
        vector_store,
        cache: IndexCache,
        chunk_size: int = 1500,
        chunk_overlap: int = 200,
        batch_size: int = 100,
        max_workers: int = 8,
        exclude_patterns: Optional[List[str]] = None,
    ):
        self.repo_id = repo_id
        self.repo_path = repo_path
        self.embedder = embedder
        self.vector_store = vector_store
        self.cache = cache
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.exclude_patterns = exclude_patterns or []
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._stats = {"files_scanned": 0, "files_indexed": 0, "chunks": 0, "skipped": 0}

    async def run(self, incremental: bool = False) -> dict:
        console.print(f"[bold green]Starting ingestion for repo: {self.repo_id}[/bold green]")
        console.print(f"  Path: {self.repo_path}")
        console.print(f"  Mode: {'incremental' if incremental else 'full'}")

        batch: List[tuple[ChunkMetadata, str]] = []  # (metadata, content_for_embedding)

        async for file_path in scan_repo(self.repo_path, self.exclude_patterns, incremental):
            self._stats["files_scanned"] += 1
            file_hash = self.cache.get_file_hash(str(file_path))

            if self.cache.is_indexed(self.repo_id, str(file_path), file_hash):
                self._stats["skipped"] += 1
                continue

            chunks = await self._parse_file(file_path)
            if not chunks:
                continue

            chunks = chunk_file_output(chunks, self.chunk_size, self.chunk_overlap)
            metadatas = [extract_metadata(c, self.repo_id, file_hash) for c in chunks]

            # Remove old vectors for this file if re-indexing
            await self.vector_store.delete_by_filter(
                collection="code_chunks",
                filter={"repo_id": self.repo_id, "file": str(file_path)},
            )

            for meta in metadatas:
                batch.append(meta)

            if len(batch) >= self.batch_size:
                await self._flush_batch(batch)
                batch = []

            self.cache.mark_indexed(self.repo_id, str(file_path), file_hash, len(metadatas))
            self._stats["files_indexed"] += 1

            if self._stats["files_indexed"] % 100 == 0:
                logger.info(
                    f"Progress: {self._stats['files_indexed']} files, "
                    f"{self._stats['chunks']} chunks indexed"
                )

        if batch:
            await self._flush_batch(batch)

        console.print(f"[bold green]Ingestion complete![/bold green]")
        console.print(f"  Files scanned: {self._stats['files_scanned']}")
        console.print(f"  Files indexed: {self._stats['files_indexed']}")
        console.print(f"  Files skipped: {self._stats['skipped']}")
        console.print(f"  Chunks stored: {self._stats['chunks']}")
        return self._stats

    async def _parse_file(self, file_path: Path) -> List[CodeChunk]:
        loop = asyncio.get_event_loop()
        parser = get_parser(file_path.suffix)
        try:
            return await loop.run_in_executor(self._executor, parser.parse, file_path)
        except Exception as e:
            logger.warning(f"Parse error {file_path}: {e}")
            return []

    async def _flush_batch(self, batch: List[ChunkMetadata]):
        if not batch:
            return
        texts = [m.content for m in batch]
        try:
            embeddings = await self.embedder.embed_batch(texts)
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return

        points = []
        for meta, embedding in zip(batch, embeddings):
            points.append(IndexedChunk(
                id=str(uuid.uuid4()),
                metadata=meta,
                embedding=embedding,
            ))

        await self.vector_store.upsert(collection="code_chunks", chunks=points)
        self._stats["chunks"] += len(points)
