import json
import os
from typing import List, Optional

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

_PROMPT = (
    "You are a code search assistant. Given a developer's search query, "
    "generate {n} semantically equivalent variations that would help find relevant code. "
    "Focus on: synonyms, implementation-level terms, alternative phrasings, related concepts.\n\n"
    "Original query: {query}\n\n"
    "Return ONLY the {n} variations as a JSON array of strings. Example: [\"var1\", \"var2\"]"
)


class QueryExpander:
    def __init__(self, config: dict, query_cache=None):
        self._config = config
        self._cache = query_cache
        self._client = None
        self._enabled = bool(os.getenv(config.get("api_key_env", "ANTHROPIC_API_KEY"), ""))

    def _get_client(self):
        if self._client is None:
            import anthropic
            api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    async def expand(self, query: str, n: int = 3) -> List[str]:
        if not self._enabled or not query.strip():
            return [query]

        cache_key = f"__expand__{query}__{n}"
        if self._cache:
            cached = self._cache.get(cache_key)
            if cached:
                return cached.get("expansions", [query])

        try:
            expansions = self._call_llm(query, n)
            result = [query] + [e for e in expansions if e and e.strip() != query]
            if self._cache:
                self._cache.set(cache_key, {"expansions": result})
            return result
        except Exception as e:
            logger.warning(f"Query expansion failed, using original: {e}")
            return [query]

    @with_retry(max_attempts=2, base_delay=0.5)
    def _call_llm(self, query: str, n: int) -> List[str]:
        client = self._get_client()
        model = self._config.get("expander_model", "claude-haiku-4-5-20251001")
        msg = client.messages.create(
            model=model,
            max_tokens=250,
            messages=[{"role": "user", "content": _PROMPT.format(query=query, n=n)}],
        )
        text = msg.content[0].text.strip()
        start, end = text.find("["), text.rfind("]") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
        return []
