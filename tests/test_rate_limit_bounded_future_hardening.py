"""Hostile __class__ on the callback awaitable must not kill the retry.

Confirmed hole (2026-12-17 probe, HOLES=3/8): inspect.isawaitable on
the callback's return value and raw isinstance(awaitable,
asyncio.Future) in the budget-exhausted arm of _bounded both consult
__class__, so a descriptor raising KeyboardInterrupt/SystemExit with
a secret in the message escaped the callback guard verbatim and the
retry never reached its second attempt.  Classification now goes
through _inspect_safe and the real type (issubclass(type(...)));
honest futures/coroutines/callbacks are unchanged.
"""
import asyncio

import pytest
from graphiti_core.llm_client.errors import RateLimitError

import core.rate_limit_retry as rlr
from core.rate_limit_retry import with_rate_limit_retry

SECRET = "SECRET-0955"


class _Boom(BaseException):
    pass


def _hostile_awaitable(exc):
    class Hostile:
        @property
        def __class__(self):
            raise exc

        def __await__(self):
            yield from ()

    return Hostile()


def _spoof_awaitable(cls):
    class Spoof:
        @property
        def __class__(self):
            return cls

        def __await__(self):
            yield from ()

    return Spoof()


async def _run(callback, *, exhaust_budget=True, monkeypatch=None):
    """One rate-limit hit, then success; optionally fake the clock so
    the callback budget is already spent when its awaitable is seen."""
    op_calls = 0
    ticks = {"n": 0}

    async def operation():
        nonlocal op_calls
        op_calls += 1
        if op_calls == 1:
            raise RateLimitError("rate limited")
        return "ok"

    if exhaust_budget:
        class FakeTime:
            @staticmethod
            def monotonic():
                ticks["n"] += 1
                return 1000.0 if ticks["n"] <= 3 else 2000.0

        monkeypatch.setattr(rlr, "time", FakeTime)

    result = await with_rate_limit_retry(
        operation, op_name="test", max_attempts=3,
        base_sleep=0.05, max_sleep=0.05, max_total_sleep=5.0,
        on_rate_limit=callback)
    return result, op_calls


_EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET), _Boom(SECRET),
         RuntimeError(SECRET)]


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", _EXCS)
async def test_hostile_awaitable_budget_exhausted(exc, monkeypatch):
    result, op_calls = await _run(
        lambda s, a: _hostile_awaitable(exc), monkeypatch=monkeypatch)
    assert (result, op_calls) == ("ok", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [asyncio.Future, asyncio.Task])
async def test_spoofed_future_claim_attests_nothing(cls, monkeypatch):
    result, op_calls = await _run(
        lambda s, a: _spoof_awaitable(cls), monkeypatch=monkeypatch)
    assert (result, op_calls) == ("ok", 2)


@pytest.mark.asyncio
async def test_honest_future_cancelled_when_budget_spent(monkeypatch):
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    result, op_calls = await _run(lambda s, a: fut, monkeypatch=monkeypatch)
    assert (result, op_calls) == ("ok", 2)
    assert fut.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", _EXCS)
async def test_hostile_callback_object_still_runs(exc):
    """iscoroutinefunction consults __class__ too; the callable itself
    is honest and must still be notified (in a thread)."""
    seen = []

    class Callback:
        @property
        def __class__(self):
            raise exc

        def __call__(self, sleep_s, attempt):
            seen.append(attempt)

    result, op_calls = await _run(Callback(), exhaust_budget=False)
    assert (result, op_calls) == ("ok", 2)
    assert seen == [1]


@pytest.mark.asyncio
async def test_honest_async_callback_still_awaited():
    seen = []

    async def callback(sleep_s, attempt):
        seen.append(attempt)

    result, op_calls = await _run(callback, exhaust_budget=False)
    assert (result, op_calls) == ("ok", 2)
    assert seen == [1]


@pytest.mark.asyncio
async def test_sync_callback_returning_coroutine_still_awaited():
    seen = []

    async def inner():
        seen.append(1)

    result, op_calls = await _run(
        lambda s, a: inner(), exhaust_budget=False)
    assert (result, op_calls) == ("ok", 2)
    assert seen == [1]
