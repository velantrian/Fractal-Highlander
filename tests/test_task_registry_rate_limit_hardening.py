"""Task registry + rate-limit retry: bounded waits, no provider hammering.

Probed 2026-12-15: base_sleep=1e-9 with max_attempts=10**9 made ~15k
provider calls in 0.5s (near-zero sleeps never spend the sleep budget);
task names kept bidi/zero-width chars; drain(timeout=1e308) was accepted;
a task stranded on a closed loop leaked in the registry forever; a
hostile error __str__ masked the rate limit; a hung on_rate_limit
callback blocked the retry indefinitely.
"""
import asyncio
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest

from core import task_registry
from core.rate_limit_retry import _provider_hint_seconds, with_rate_limit_retry
from core.task_registry import drain, pending_count, spawn


def _err(message="slow down", headers=None):
    response = MagicMock()
    response.headers = headers or {}
    return openai.RateLimitError(message=message, response=response, body=None)


@pytest.mark.asyncio
async def test_tiny_sleep_cannot_hammer_provider():
    op = AsyncMock(side_effect=_err())
    started = time.monotonic()
    with pytest.raises(openai.RateLimitError):
        await with_rate_limit_retry(
            lambda: op(), op_name="x", max_attempts=10**9,
            base_sleep=1e-9, max_sleep=1e-9, max_total_sleep=0.3,
        )
    assert op.call_count <= 10  # budget spent by the sleep floor
    assert time.monotonic() - started < 2.0


@pytest.mark.asyncio
async def test_attempts_ceiling_applies_despite_caller_bound():
    async def fake_sleep(seconds):
        pass

    op = AsyncMock(side_effect=_err())
    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep), \
            patch("core.rate_limit_retry.random.random", return_value=0.0):
        with pytest.raises(openai.RateLimitError):
            await with_rate_limit_retry(
                lambda: op(), op_name="x", max_attempts=100000,
                base_sleep=0.05, max_sleep=0.05, max_total_sleep=1e9,
            )
    assert op.call_count == 100


@pytest.mark.asyncio
async def test_hung_callback_is_bounded_and_retry_continues():
    async def hung(seconds, attempt):
        await asyncio.sleep(60)

    op = AsyncMock(side_effect=[_err("try again in 0.1s"), "ok"])
    started = time.monotonic()
    with patch("core.rate_limit_retry.MAX_CALLBACK_SECONDS", 0.05):
        assert await with_rate_limit_retry(
            lambda: op(), op_name="x", on_rate_limit=hung) == "ok"
    assert time.monotonic() - started < 5.0


def test_hostile_error_str_does_not_mask_rate_limit():
    class Hostile(Exception):
        def __str__(self):
            raise RuntimeError("boom")

    assert _provider_hint_seconds(Hostile()) is None
    # Oversized Retry-After is inf, not silence (2026-12-16 boundary
    # cycle): unreadable stated limit must stop at the budget, not
    # fall back to short backoff hammering. A list value (repeated
    # header) is parsed as the max element since 2026-12-16.
    assert _provider_hint_seconds(
        _err(headers={"retry-after": "9" * 5000})) == float("inf")
    assert _provider_hint_seconds(_err(headers={"retry-after": ["7"]})) == 7.0
    assert _provider_hint_seconds(_err(headers={"retry-after": "7"})) == 7.0


@pytest.mark.asyncio
async def test_task_name_strips_bidi_and_zero_width():
    async def sleeper():
        await asyncio.sleep(10)

    task = spawn(sleeper(), name="verify\u202e:evil\u200b\ufeffname")
    try:
        assert "\u202e" not in task.get_name()
        assert "\u200b" not in task.get_name()
        assert "\ufeff" not in task.get_name()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_background_failure_logs_type_not_message(caplog):
    async def boom():
        raise RuntimeError("secret-user-content")

    with caplog.at_level(logging.ERROR, logger="core.task_registry"):
        task = spawn(boom(), name="probe:1")
        await asyncio.sleep(0.02)
    assert "error_type=RuntimeError" in caplog.text
    assert "secret-user-content" not in caplog.text
    with pytest.raises(RuntimeError):
        await task


@pytest.mark.asyncio
async def test_drain_rejects_astronomical_timeout():
    with pytest.raises(ValueError):
        await drain(timeout=1e308)
    with pytest.raises(ValueError):
        await drain(timeout=1.0, cancel_grace=1e308)


def test_task_stranded_on_closed_loop_is_pruned():
    async def sleeper():
        await asyncio.sleep(60)

    loop = asyncio.new_event_loop()
    try:
        async def make():
            return spawn(sleeper(), name="stranded:1")

        loop.run_until_complete(make())
    finally:
        loop.close()
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_spawn_cap_closes_coroutine(monkeypatch):
    async def sleeper():
        await asyncio.sleep(10)

    monkeypatch.setattr(task_registry, "MAX_PENDING_TASKS", pending_count() + 1)
    first = spawn(sleeper(), name="cap:first")
    coro = sleeper()
    try:
        with pytest.raises(RuntimeError, match="registry is full"):
            spawn(coro, name="cap:second")
        assert coro.cr_frame is None  # closed, not left never-awaited
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
