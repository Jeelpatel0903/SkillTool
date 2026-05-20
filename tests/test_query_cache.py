"""Tests for QueryCache."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import pytest

from utils.query_cache import QueryCache


@pytest.fixture
def cache(tmp_path):
    db = str(tmp_path / "test_cache.db")
    return QueryCache(db_path=db, ttl_seconds=60)


def test_miss_on_empty_cache(cache):
    assert cache.get("some query") is None


def test_set_and_get(cache):
    payload = {"context": "def foo(): pass", "tokens_used": 10}
    cache.set("find foo function", payload)
    result = cache.get("find foo function")
    assert result == payload


def test_case_insensitive_lookup(cache):
    payload = {"context": "result", "tokens_used": 5}
    cache.set("Find Foo", payload)
    assert cache.get("find foo") == payload
    assert cache.get("FIND FOO") == payload


def test_strip_whitespace(cache):
    payload = {"context": "result", "tokens_used": 5}
    cache.set("  query  ", payload)
    assert cache.get("query") == payload


def test_ttl_expiry(tmp_path):
    db = str(tmp_path / "ttl_cache.db")
    cache = QueryCache(db_path=db, ttl_seconds=1)
    cache.set("expiring query", {"data": "x"})
    assert cache.get("expiring query") is not None
    time.sleep(1.1)
    assert cache.get("expiring query") is None


def test_invalidate_clears_all(cache):
    cache.set("q1", {"data": "a"})
    cache.set("q2", {"data": "b"})
    cache.invalidate()
    assert cache.get("q1") is None
    assert cache.get("q2") is None


def test_get_stats(cache):
    cache.set("query1", {"data": "a"})
    cache.get("query1")
    cache.get("query1")
    stats = cache.get_stats()
    assert stats["cached_queries"] == 1
    assert stats["total_hits"] >= 2


def test_overwrite_existing(cache):
    cache.set("q", {"v": 1})
    cache.set("q", {"v": 2})
    result = cache.get("q")
    assert result == {"v": 2}
