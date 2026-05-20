from typing import List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class SemanticDeduplicator:
    """Detect and skip near-duplicate chunks during ingestion (cosine similarity threshold)."""

    def __init__(self, threshold: float = 0.98, enabled: bool = True):
        self._threshold = threshold
        self._enabled = enabled
        self._seen: List[List[float]] = []
        self._count_skipped = 0

    def reset(self):
        self._seen = []
        self._count_skipped = 0

    def is_duplicate(self, embedding: List[float]) -> bool:
        if not self._enabled or not embedding or not self._seen:
            self._seen.append(embedding)
            return False
        try:
            import numpy as np
            vec = np.array(embedding, dtype=float)
            seen = np.array(self._seen, dtype=float)
            # Cosine similarity: normalize then dot product
            vec_norm = vec / (np.linalg.norm(vec) + 1e-9)
            seen_norms = seen / (np.linalg.norm(seen, axis=1, keepdims=True) + 1e-9)
            similarities = seen_norms @ vec_norm
            if float(np.max(similarities)) > self._threshold:
                self._count_skipped += 1
                return True
        except ImportError:
            pass  # numpy not available — skip dedup
        self._seen.append(embedding)
        return False

    @property
    def skipped(self) -> int:
        return self._count_skipped
