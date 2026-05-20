"""Tests for the retry decorator."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import asyncio
import pytest
from unittest.mock import AsyncMock, patch

from utils.retry import with_retry


@pytest.mark.asyncio
async def test_succeeds_on_first_attempt():
    calls = []

    @with_retry(max_attempts=3, base_delay=0.01)
    async def fn():
        calls.append(1)
        return "ok"

    result = await fn()
    assert result == "ok"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_retries_on_failure_then_succeeds():
    calls = []

    @with_retry(max_attempts=3, base_delay=0.01)
    async def fn():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("transient error")
        return "ok"

    result = await fn()
    assert result == "ok"
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_raises_after_max_attempts():
    calls = []

    @with_retry(max_attempts=3, base_delay=0.01)
    async def fn():
        calls.append(1)
        raise ValueError("always fails")

    with pytest.raises(ValueError, match="always fails"):
        await fn()

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_only_retries_specified_exceptions():
    calls = []

    @with_retry(max_attempts=3, base_delay=0.01, exceptions=(IOError,))
    async def fn():
        calls.append(1)
        raise ValueError("not retried")

    with pytest.raises(ValueError):
        await fn()

    assert len(calls) == 1  # No retries for ValueError


@pytest.mark.asyncio
async def test_exponential_backoff_delays():
    delays = []

    async def fake_sleep(d):
        delays.append(d)

    @with_retry(max_attempts=3, base_delay=1.0)
    async def fn():
        raise ValueError("fail")

    with patch("asyncio.sleep", side_effect=fake_sleep):
        with pytest.raises(ValueError):
            await fn()

    assert len(delays) == 2  # Two retries = two sleeps
    assert delays[0] == 1.0   # base_delay * 2^0
    assert delays[1] == 2.0   # base_delay * 2^1
