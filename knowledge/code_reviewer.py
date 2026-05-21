import os
from pathlib import Path
from typing import Optional

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

_REVIEW_PROMPT = """You are an expert code reviewer. Analyze this code and provide structured feedback.

**File**: {file_path}
**Language**: {language}

**Code**:
```{language}
{code}
```
{context_section}
Provide a structured review covering:

## Summary
What this code does in 2-3 sentences.

## Issues Found
Bugs, anti-patterns, or correctness problems. Format each as:
**[SEVERITY: HIGH|MEDIUM|LOW]** Description (line reference if possible)

## Style & Convention Violations
Naming, formatting, or consistency issues.

## Security Considerations
Input validation, injection risks, auth issues, exposed secrets.

## Improvement Opportunities
Performance, readability, or maintainability improvements.

## Overall Assessment
Rating: **GOOD** / **NEEDS_WORK** / **CRITICAL_ISSUES** — one sentence justification."""

_LANG_MAP = {
    ".py": "python", ".ts": "typescript", ".tsx": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".java": "java",
    ".go": "go", ".rs": "rust", ".cs": "csharp", ".php": "php",
    ".rb": "ruby", ".kt": "kotlin", ".swift": "swift",
    ".cpp": "cpp", ".c": "c", ".vue": "vue", ".svelte": "svelte",
    ".sh": "bash", ".sql": "sql", ".html": "html", ".css": "css",
}


class CodeReviewer:
    def __init__(self, config: dict, search_engine=None, reranker=None):
        self._config = config
        self._search = search_engine
        self._reranker = reranker
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    async def review(
        self,
        code_content: str,
        file_path: str = "unknown",
        repo_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        lang = language or _LANG_MAP.get(Path(file_path).suffix.lower(), "unknown")
        context_section = ""
        if self._search and repo_id:
            context_section = await self._fetch_context(code_content, repo_id)
            if context_section:
                context_section = f"\n**Codebase Context** (similar patterns):\n{context_section}\n"

        prompt = _REVIEW_PROMPT.format(
            file_path=file_path, language=lang,
            code=code_content[:8000],
            context_section=context_section,
        )
        review_text = await self._call_llm(prompt)
        return {"file": file_path, "language": lang, "review": review_text, "repo_id": repo_id}

    async def _fetch_context(self, code: str, repo_id: str) -> str:
        try:
            results = await self._search.search(
                query=code[:400], collection="code_chunks",
                top_k=3, filter={"repo_id": repo_id, "is_test": False},
            )
            if self._reranker:
                results = self._reranker.rerank(code[:200], results, 3)
            parts = []
            for r in results[:3]:
                meta = r.metadata
                parts.append(
                    f"# {meta.get('file', '')} ({meta.get('name', '')})\n"
                    f"```{meta.get('language', '')}\n{meta.get('content', '')[:500]}\n```"
                )
            return "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"Context fetch for review failed: {e}")
            return ""

    @with_retry(max_attempts=3, base_delay=1.0)
    async def _call_llm(self, prompt: str) -> str:
        api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        if not api_key:
            return "ANTHROPIC_API_KEY not configured. Cannot perform code review."
        client = self._get_client()
        msg = client.messages.create(
            model=self._config.get("model", "claude-sonnet-4-6"),
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
