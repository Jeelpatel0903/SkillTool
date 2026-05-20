from typing import List, Optional

from vectordb.base_store import SearchResult
from utils.token_counter import count_tokens, truncate_to_tokens


def build_context(results: List[SearchResult], max_tokens: int = 3000) -> str:
    if not results:
        return ""

    parts = []
    total_tokens = 0

    for result in results:
        meta = result.metadata
        file_path = meta.get("file", "unknown")
        start_line = meta.get("start_line", 0)
        end_line = meta.get("end_line", 0)
        language = meta.get("language", "")
        content = meta.get("content", "")

        header = f"[{file_path}:{start_line}-{end_line}]"
        chunk = f"{header}\n```{language}\n{content}\n```"
        chunk_tokens = count_tokens(chunk)

        if total_tokens + chunk_tokens > max_tokens:
            remaining = max_tokens - total_tokens
            if remaining < 100:
                break
            chunk = truncate_to_tokens(chunk, remaining)
            parts.append(chunk)
            break

        parts.append(chunk)
        total_tokens += chunk_tokens

    return "\n\n".join(parts)


def build_rich_context(results: List[SearchResult], max_tokens: int = 3000) -> dict:
    """Returns both the formatted context string and structured chunk list."""
    context = build_context(results, max_tokens)
    chunks = []
    for r in results:
        chunks.append({
            "file": r.metadata.get("file", ""),
            "name": r.metadata.get("name", ""),
            "type": r.metadata.get("type", ""),
            "layer": r.metadata.get("layer", ""),
            "language": r.metadata.get("language", ""),
            "score": r.score,
            "start_line": r.metadata.get("start_line", 0),
            "end_line": r.metadata.get("end_line", 0),
            "content": r.metadata.get("content", ""),
        })
    return {"context": context, "chunks": chunks, "tokens_used": count_tokens(context)}
