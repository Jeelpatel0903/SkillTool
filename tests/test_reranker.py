"""Tests for the Reranker (cross-encoder + score-sort fallback)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

# Import directly to avoid triggering vectordb __init__ (which needs qdrant_client)
import importlib.util, types

# Stub out vectordb so reranker can be imported without qdrant_client
_fake_base = types.ModuleType("vectordb.base_store")

class _SearchResult:
    def __init__(self, score=0.0, metadata=None):
        self.score = score
        self.metadata = metadata or {}

_fake_base.SearchResult = _SearchResult
sys.modules.setdefault("vectordb", types.ModuleType("vectordb"))
sys.modules["vectordb.base_store"] = _fake_base

from retrieval.reranker import Reranker


class FakeResult:
    def __init__(self, name: str, score: float, content: str = ""):
        self.score = score
        self.metadata = {"name": name, "content": content or f"code for {name}"}


class TestRerankerFallback:
    """Tests for the score-sort fallback path (no cross-encoder model)."""

    def test_sorts_by_score_descending(self):
        reranker = Reranker(model_name=None, top_k=10)
        results = [
            FakeResult("c", 0.3),
            FakeResult("a", 0.9),
            FakeResult("b", 0.6),
        ]
        ranked = reranker.rerank("query", results, top_k=3)
        assert [r.metadata["name"] for r in ranked] == ["a", "b", "c"]

    def test_respects_top_k(self):
        reranker = Reranker(model_name=None, top_k=10)
        results = [FakeResult(f"r{i}", float(i)) for i in range(10)]
        ranked = reranker.rerank("query", results, top_k=3)
        assert len(ranked) == 3

    def test_uses_instance_top_k_when_not_passed(self):
        reranker = Reranker(model_name=None, top_k=4)
        results = [FakeResult(f"r{i}", float(i)) for i in range(10)]
        ranked = reranker.rerank("query", results)
        assert len(ranked) == 4

    def test_empty_results(self):
        reranker = Reranker(model_name=None, top_k=10)
        ranked = reranker.rerank("query", [], top_k=5)
        assert ranked == []

    def test_fewer_results_than_top_k(self):
        reranker = Reranker(model_name=None, top_k=10)
        results = [FakeResult("only", 0.5)]
        ranked = reranker.rerank("query", results, top_k=10)
        assert len(ranked) == 1

    def test_invalid_model_falls_back_gracefully(self):
        # Model that doesn't exist should fall back to score sort
        reranker = Reranker(model_name="nonexistent-model-xyz", top_k=5)
        results = [FakeResult("a", 0.8), FakeResult("b", 0.3)]
        ranked = reranker.rerank("query", results, top_k=2)
        assert len(ranked) == 2
        assert ranked[0].metadata["name"] == "a"
