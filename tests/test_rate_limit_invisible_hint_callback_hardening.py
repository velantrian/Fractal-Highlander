"""Rate-limit invisible hints, log twins, stubborn callback.

Probed 2026-12-15 ~22:14 CET: an invisible glyph inside the provider
hint ("try again in 5<blank>s", "retry-after<blank>: 3600") made the
stated limit unreadable, so the retry went early and hammered the
provider; blank glyphs survived _safe_log as an invisible twin
op_name; a cancellation-resistant on_rate_limit callback hung the
retry past every budget because plain wait_for awaits cancellation;
outer cancellation during the callback was swallowed as a callback
error; _safe_text built a multi-megabyte str(error) to keep 200 chars.
"""
import asyncio
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from core.rate_limit_retry import (
    _parse_retry_after,
    _provider_hint_seconds,
    _safe_log,
    _safe_text,
    with_rate_limit_retry,
)

INVISIBLES = ["\u2800", "\ufffc", "\u3164", "\ue000", "\ufffe",
              "\ua9c0", "\u034f", "\u17b4", "\ufe0f"]


def _err(message, headers=None):
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(429, request=request, headers=headers or {})
    return openai.RateLimitError(message, response=response, body=None)


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_invisible_inside_prose_hint_still_states_the_limit(glyph):
    assert _provider_hint_seconds(
        _err(f"try again in 5{glyph}s")) == pytest.approx(5.0)
    assert _provider_hint_seconds(
        _err(f"try{glyph}again in 5s")) == pytest.approx(5.0)
    assert _provider_hint_seconds(
        _err(f"try again in{glyph}5s")) == pytest.approx(5.0)


def test_combining_mark_inside_hint_and_sentence_scope_kept():
    assert _provider_hint_seconds(
        _err("try again in 5\u0301s")) == pytest.approx(5.0)
    # A later sentence's duration is still not part of the hint.
    assert _provider_hint_seconds(
        _err("try again in 5s\nwindow 2 hours")) == pytest.approx(5.0)
    assert _provider_hint_seconds(_err("try again in 1.5.2s")) is None


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_invisible_header_name_and_value_still_state_the_limit(glyph):
    err = _err("slow down")
    err.response = SimpleNamespace(headers={f"retry-after{glyph}": "3600"})
    assert _provider_hint_seconds(err) == pytest.approx(3600.0)
    assert _parse_retry_after(f"3600{glyph}") == pytest.approx(3600.0)
    assert _parse_retry_after(f"{glyph}3600") == pytest.approx(3600.0)


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_safe_log_blanks_invisible_twins(glyph):
    cleaned = _safe_log(f"op{glyph}x")
    assert glyph not in cleaned
    assert cleaned.startswith("op") and cleaned.endswith("x")


def test_safe_text_slices_error_arg_without_building_huge_str():
    class HugeError(Exception):
        def __str__(self):  # must never be consulted for the slice
            raise AssertionError("str() built the whole message")

    err = HugeError("x" * 1_000_000)
    assert _safe_text(err, 100) == "x" * 100


@pytest.mark.asyncio
async def test_cancellation_resistant_callback_cannot_hang_retry():
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _err("slow down")
        return "ok"

    async def stubborn(sleep_s, attempt):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(30)

    started = time.monotonic()
    result = await asyncio.wait_for(
        with_rate_limit_retry(
            operation, op_name="x", base_sleep=0.1, max_sleep=0.2,
            max_total_sleep=1.0, on_rate_limit=stubborn),
        timeout=5)
    assert result == "ok"
    assert time.monotonic() - started < 3


@pytest.mark.asyncio
async def test_outer_cancellation_during_callback_propagates():
    async def operation():
        raise _err("slow down")

    async def slow_callback(sleep_s, attempt):
        await asyncio.sleep(30)

    task = asyncio.ensure_future(with_rate_limit_retry(
        operation, op_name="x", base_sleep=0.1, max_sleep=0.2,
        max_total_sleep=10.0, on_rate_limit=slow_callback))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
