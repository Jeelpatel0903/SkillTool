from functools import lru_cache
from typing import Optional

try:
    import tiktoken
    _ENCODER = tiktoken.get_encoding("cl100k_base")
    _HAS_TIKTOKEN = True
except Exception:
    _HAS_TIKTOKEN = False


def count_tokens(text: str) -> int:
    if _HAS_TIKTOKEN:
        return len(_ENCODER.encode(text))
    return len(text) // 4


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if not _HAS_TIKTOKEN:
        return text[: max_tokens * 4]
    tokens = _ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _ENCODER.decode(tokens[:max_tokens])
