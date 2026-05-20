import subprocess
from typing import List, Optional

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)


class DiffAnalyzer:
    def __init__(self, llm_config: dict, vector_store=None, embedder=None):
        self._config = llm_config
        self._store = vector_store
        self._embedder = embedder

    def get_diff(self, repo_path: str, base: str = "HEAD~1", head: str = "HEAD") -> str:
        try:
            result = subprocess.run(
                ["git", "diff", f"{base}..{head}", "--unified=3"],
                cwd=repo_path, capture_output=True, text=True, timeout=30,
            )
            return result.stdout[:15000]
        except Exception as e:
            logger.warning(f"git diff failed: {e}")
            return ""

    def get_changed_files(self, repo_path: str, base: str = "HEAD~1") -> List[str]:
        try:
            result = subprocess.run(
                ["git", "diff", "--name-only", f"{base}..HEAD"],
                cwd=repo_path, capture_output=True, text=True, timeout=10,
            )
            return [l for l in result.stdout.splitlines() if l.strip()]
        except Exception as e:
            logger.warning(f"git diff --name-only failed: {e}")
            return []

    def get_commit_message(self, repo_path: str, ref: str = "HEAD") -> str:
        try:
            result = subprocess.run(
                ["git", "log", "-1", "--pretty=%B", ref],
                cwd=repo_path, capture_output=True, text=True, timeout=10,
            )
            return result.stdout.strip()
        except Exception:
            return ""

    async def explain_diff(
        self,
        repo_path: str,
        repo_id: str,
        base: str = "HEAD~1",
        head: str = "HEAD",
    ) -> str:
        diff = self.get_diff(repo_path, base, head)
        if not diff:
            return "No changes detected between the specified refs."

        changed_files = self.get_changed_files(repo_path, base)
        commit_msg = self.get_commit_message(repo_path)

        # Build context from vector store if available
        context_text = ""
        if self._store and self._embedder and changed_files:
            context_parts = []
            for f in changed_files[:5]:
                try:
                    vec = await self._embedder.embed_one(f"file {f}")
                    results = await self._store.search(
                        collection="code_chunks",
                        query_vector=vec,
                        top_k=2,
                        filter={"repo_id": repo_id, "file": f},
                    )
                    for r in results:
                        context_parts.append(
                            f"# {r.metadata.get('file','')}\n"
                            f"```\n{r.metadata.get('content','')[:500]}\n```"
                        )
                except Exception:
                    pass
            context_text = "\n\n".join(context_parts[:3])

        prompt = f"""Analyze this git diff and explain clearly:

1. **What changed** — technical summary of modifications
2. **Why it likely changed** — based on commit message and patterns
3. **Impact** — which parts of the system may be affected
4. **Risks** — anything to watch out for or test

Commit message: {commit_msg or '(no message)'}

Changed files: {', '.join(changed_files)}

Diff:
```
{diff}
```
{f'Codebase context:{chr(10)}{context_text}' if context_text else ''}

Provide a clear, developer-friendly explanation."""

        return await self._call_llm(prompt)

    async def summarize_diff(self, repo_path: str, base: str = "HEAD~1") -> str:
        """One-liner per changed file."""
        changed = self.get_changed_files(repo_path, base)
        if not changed:
            return "No changed files."
        lines = [f"Changed files ({len(changed)} total):"]
        diff = self.get_diff(repo_path, base)
        for f in changed[:20]:
            lines.append(f"  • {f}")
        lines.append(f"\nDiff summary ({len(diff)} chars).")
        return "\n".join(lines)

    @with_retry(max_attempts=3, base_delay=1.0)
    async def _call_llm(self, prompt: str) -> str:
        import anthropic, os
        api_key = os.getenv(self._config.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        if not api_key:
            return "ANTHROPIC_API_KEY not configured. Cannot analyze diff."
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=self._config.get("model", "claude-sonnet-4-6"),
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
