"""Retry-After case spellings, prose-hint scope, callback budget honesty.

Found 2026-12-15: a plain-dict ``RETRY-AFTER`` header was ignored (retry
hammered a stated 3600s limit), prose parsing summed every duration in
the message ("try again in 5s. Your quota resets in 2 hours" -> 7205s,
honest retry refused), callback time plus the full sleep overshot
``max_total_sleep`` (1.5s waited under a 1.0s budget), and a callback
whose ``__bool__`` raised masked the rate limit.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from graphiti_core.llm_client.errors import RateLimitError

from core.rate_limit_retry import _provider_hint_seconds, with_rate_limit_retry


def _err(message="slow down", headers=None):
    error = RateLimitError(message)
    if headers is not None:
        error.response = SimpleNamespace(headers=headers)
    return error


@pytest.mark.parametrize("key", [
    "RETRY-AFTER", "Retry-after", "rEtRy-AfTeR", " Retry-After ",
    b"retry-after", b"RETRY-AFTER",
])
def test_header_name_case_spellings_are_honoured(key):
    assert _provider_hint_seconds(_err(headers={key: "3600"})) == 3600.0


def test_largest_hint_wins_across_case_spellings():
    headers = {"retry-after": "0", "RETRY-AFTER": "900"}
    assert _provider_hint_seconds(_err(headers=headers)) == 900.0


def test_prose_hint_stops_at_sentence_boundary():
    assert _provider_hint_seconds(_err(
        "Please try again in 5s. Your quota resets in 2 hours")) == 5.0
    assert _provider_hint_seconds(_err(
        "try again in 5s do not retry for 2 hours")) == 5.0
    assert _provider_hint_seconds(_err(
        "try again in 5s\nwindow 2 hours")) == 5.0


def test_prose_hint_contiguous_compounds_still_parse():
    assert _provider_hint_seconds(_err("try again in 6m0s")) == 360.0
    assert _provider_hint_seconds(
        _err("try again in 1 minute and 30 seconds")) == 90.0
    assert _provider_hint_seconds(_err("try again in 1h, 30m")) == 5400.0
    assert _provider_hint_seconds(_err("try again in 1.5.2s")) is None


@pytest.mark.asyncio
async def test_callback_time_counts_toward_sleep_not_on_top():
    calls = 0

    async def op():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _err("try again in 0.1s")
        return "ok"

    async def callback(seconds, attempt):
        await asyncio.sleep(0.9)

    started = time.monotonic()
    with patch("core.rate_limit_retry.random.random", return_value=0.0):
        result = await with_rate_limit_retry(
            op, op_name="x", max_total_sleep=1.0, on_rate_limit=callback)
    elapsed = time.monotonic() - started
    assert result == "ok"
    # Hint wait (0.6s) is honoured, budget (1.0s) is not overshot.
    assert 0.6 <= elapsed < 1.2


@pytest.mark.asyncio
async def test_hostile_bool_callback_does_not_mask_rate_limit():
    class EvilCallback:
        def __bool__(self):
            raise RuntimeError("bool boom")

        def __call__(self, seconds, attempt):
            pass

    calls = 0

    async def op():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _err("try again in 0.01s")
        return "ok"

    with patch("core.rate_limit_retry.random.random", return_value=0.0):
        assert await with_rate_limit_retry(
            op, op_name="x", on_rate_limit=EvilCallback()) == "ok"
