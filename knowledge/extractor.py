import uuid
from pathlib import Path
from typing import List, Optional

from ingestion.models import IndexedChunk, ChunkMetadata
from utils.logger import get_logger

logger = get_logger(__name__)

_ARCHITECTURE_PROMPT = """Analyze the following code samples from a codebase and extract:

1. **Architecture Overview**: What is the overall architecture? (layered, microservices, MVC, clean architecture, etc.)
2. **Technology Stack**: What frameworks, libraries, and patterns are used?
3. **Naming Conventions**: How are files, classes, methods, and variables named?
4. **Layer Responsibilities**: What does each layer (controller/service/repository/etc.) do?
5. **Design Patterns**: What recurring patterns appear in the codebase?
6. **Code Style Rules**: Indentation, comments, error handling patterns.

Code samples:
{samples}

Provide a concise, structured summary that a developer can use to write consistent new code."""

_CONVENTION_PROMPT = """Extract ONLY the naming and coding conventions from these code samples.
List them as clear rules:
- File naming: ...
- Class naming: ...
- Method naming: ...
- Variable naming: ...
- Error handling: ...
- Comments/docs: ...

Samples:
{samples}"""

_PATTERN_PROMPT = """Identify design patterns in these code samples. For each pattern found:
1. Pattern name
2. Where it's used
3. Canonical example from the code

Samples:
{samples}"""


class KnowledgeExtractor:
    def __init__(self, config: dict, embedder, vector_store):
        self._config = config
        self._embedder = embedder
        self._store = vector_store
        self._client = None

    def _get_client(self):
        if self._client is None:
            import os, anthropic
            api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    async def extract_and_store(self, repo_id: str, repo_path: str, max_files: int = 50):
        logger.info(f"Extracting knowledge for repo: {repo_id}")
        samples = self._sample_files(repo_path, max_files)
        if not samples:
            logger.warning("No sample files found for knowledge extraction")
            return

        sample_text = "\n\n---\n\n".join(samples[:max_files])

        # Extract architecture overview
        arch_doc = await self._call_llm(_ARCHITECTURE_PROMPT.format(samples=sample_text[:20000]))
        await self._store_knowledge(repo_id, "architecture_overview", arch_doc, "knowledge_base")

        # Extract conventions
        convention_doc = await self._call_llm(_CONVENTION_PROMPT.format(samples=sample_text[:15000]))
        await self._store_knowledge(repo_id, "coding_conventions", convention_doc, "knowledge_base")

        # Extract patterns
        pattern_doc = await self._call_llm(_PATTERN_PROMPT.format(samples=sample_text[:15000]))
        await self._store_knowledge(repo_id, "design_patterns", pattern_doc, "pattern_catalog")

        logger.info(f"Knowledge extraction complete for repo: {repo_id}")

    def _sample_files(self, repo_path: str, max_files: int) -> List[str]:
        root = Path(repo_path)
        samples = []
        extensions = [".py", ".cs", ".ts", ".tsx", ".java"]

        for ext in extensions:
            for f in sorted(root.rglob(f"*{ext}"))[:max_files // len(extensions) + 1]:
                try:
                    content = f.read_text(encoding="utf-8", errors="ignore")
                    if content.strip():
                        rel_path = f.relative_to(root)
                        samples.append(f"# File: {rel_path}\n{content[:2000]}")
                except Exception:
                    continue
            if len(samples) >= max_files:
                break

        return samples[:max_files]

    async def _call_llm(self, prompt: str) -> str:
        try:
            client = self._get_client()
            model = self._config.get("model", "claude-sonnet-4-6")
            message = client.messages.create(
                model=model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return ""

    async def _store_knowledge(self, repo_id: str, doc_type: str, content: str, collection: str):
        if not content:
            return
        embedding = await self._embedder.embed_one(content[:8000])
        meta = ChunkMetadata(
            repo_id=repo_id,
            file=f"knowledge/{doc_type}",
            language="markdown",
            layer="knowledge",
            technology="generic",
            type=doc_type,
            name=doc_type,
            content=content,
            is_interface=False,
            is_test=False,
            start_line=1,
            end_line=len(content.splitlines()),
            file_hash="",
        )
        chunk = IndexedChunk(id=str(uuid.uuid4()), metadata=meta, embedding=embedding)
        await self._store.upsert(collection=collection, chunks=[chunk])
