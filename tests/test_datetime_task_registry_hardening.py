"""BT/BV/BW/BX hardening: datetime_utils, task_registry, context_guard edges.

Probed 2026-12-15: bool silently became epoch+1s, inf/huge timestamps raised
OverflowError, naive ``now`` raised TypeError, lowercase "ok" bypassed
DEGRADED_PARTIAL, non-int source counts crashed the guard, and drain()
hung forever on a cancellation-resistant task.
"""

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone

import pytest

from core import task_registry
from core.context_guard import build_context_receipt, recall_guard_fields
from core.datetime_utils import calculate_recency_days, dt_to_iso, normalize_dt
from core.types import ContextResult


# --- datetime_utils -------------------------------------------------------

def test_bool_is_not_a_timestamp():
    assert normalize_dt(True) is None
    assert normalize_dt(False) is None


def test_non_finite_and_huge_timestamps_are_none_not_crash():
    assert normalize_dt(float("inf")) is None
    assert normalize_dt(float("-inf")) is None
    assert normalize_dt(float("nan")) is None
    assert normalize_dt(10**30) is None


def test_millisecond_timestamp_is_not_guessed():
    # 1735689600000 as seconds is year 56971: honest None, no unit guessing.
    assert normalize_dt(1735689600000) is None
    assert normalize_dt(1735689600) == datetime(2025, 1, 1, tzinfo=timezone.utc)


def test_date_object_is_midnight_utc():
    assert normalize_dt(date(2026, 12, 15)) == datetime(
        2026, 12, 15, tzinfo=timezone.utc
    )


def test_iso_string_whitespace_and_lowercase_z():
    expected = datetime(2026, 12, 15, 3, 0, tzinfo=timezone.utc)
    assert normalize_dt(" 2026-12-15T03:00:00Z ") == expected
    assert normalize_dt("2026-12-15T03:00:00z") == expected
    # Z inside the string is not a suffix: stays unparseable, not rewritten.
    assert normalize_dt("2025-06-01Z12:30:00") is None
    assert normalize_dt("   ") is None


def test_dt_to_iso_normalizes_offset_to_utc():
    plus3 = datetime(2026, 12, 15, 6, 0, tzinfo=timezone(timedelta(hours=3)))
    assert dt_to_iso(plus3) == "2026-12-15T03:00:00+00:00"


def test_recency_naive_now_is_utc_not_type_error():
    days = calculate_recency_days(
        "2026-12-01T00:00:00Z", now=datetime(2026, 12, 15)
    )
    assert days == 14.0


def test_recency_future_and_garbage_are_inf_not_fresh():
    # Contract change 2026-12-16: unknown/future age is math.inf,
    # never 0.0 "just created" (fail-open freshness).
    import math
    assert calculate_recency_days("2099-01-01T00:00:00Z") == math.inf
    assert calculate_recency_days("garbage") == math.inf


# --- context_guard --------------------------------------------------------

def _ctx(**kw):
    base = dict(text="x", token_estimate=5, sources={"episodes": 1})
    base.update(kw)
    return ContextResult(**base)


def test_lowercase_ok_does_not_bypass_degraded_partial():
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["personal"]), status="ok"
    )
    assert receipt.status == "DEGRADED_PARTIAL"


def test_negative_token_bounds_clamped():
    receipt = build_context_receipt(
        query="q", context=_ctx(token_estimate=-3), max_tokens=-5
    )
    assert receipt.max_tokens == 0
    assert receipt.token_estimate == 0


def test_guard_fields_survive_non_int_source_counts():
    receipt = build_context_receipt(
        query="q", context=_ctx(sources={"episodes": "many", "edges": None})
    )
    fields = recall_guard_fields(receipt)
    assert fields["recall_derived"] is False
    assert fields["recall_guard_authoritative"] is False


# --- task_registry --------------------------------------------------------

@pytest.mark.asyncio
async def test_drain_bounds_cancellation_resistant_task(monkeypatch):
    monkeypatch.setattr(task_registry, "CANCEL_GRACE_SECONDS", 0.2)

    stop = asyncio.Event()

    async def stubborn():
        while not stop.is_set():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                continue

    task = task_registry.spawn(stubborn(), name="stubborn-test")
    await asyncio.sleep(0.02)
    done, pending = await asyncio.wait_for(task_registry.drain(timeout=0.05), 2)
    assert (done, pending) == (0, 1)
    # Real cleanup via the flag: the task ignores cancellation, and leaving
    # it pending would hang the test loop teardown exactly like drain did.
    stop.set()
    await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_spawn_failure_is_logged_not_never_retrieved(caplog):
    async def boom():
        raise ValueError("boom-noise")

    with caplog.at_level(logging.WARNING, logger="core.task_registry"):
        task_registry.spawn(boom(), name="boom-test")
        await asyncio.sleep(0.05)
    assert any("boom-test" in r.message or "boom" in r.getMessage()
               for r in caplog.records)
    assert task_registry.pending_count() == 0


@pytest.mark.asyncio
async def test_drain_rejects_negative_timeout():
    with pytest.raises(ValueError):
        await task_registry.drain(timeout=-1)


def test_spawn_rejects_non_coroutine_and_closes_on_no_loop():
    with pytest.raises(TypeError):
        task_registry.spawn(42)  # type: ignore[arg-type]

    async def noop():
        return None

    coro = noop()
    with pytest.raises(RuntimeError):
        task_registry.spawn(coro)
    # Coroutine was closed by spawn: no "never awaited" leak.
    with pytest.raises(RuntimeError):
        coro.send(None)
