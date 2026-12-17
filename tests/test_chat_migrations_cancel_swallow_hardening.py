"""Chat-persistence/migrations driver calls must actually be bounded.

Probed 2026-12-16: both ``_execute`` helpers used ``asyncio.wait_for``.
A driver swallowing ``CancelledError`` hung the caller forever (the
unbounded probe had to be killed at 30s), and one returning after the
0.2s budget attested its forged/late result as if it had answered in
time -- a turn allocation/finalization or a migration ledger row could
be certified on a forged answer. Both now use
``core.driver_bounds.bounded_await``; the abandoned call is discarded,
never attested, and outer cancellation still propagates.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import chat_persistence as cp
from core import migrations as mig


async def _forge():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return "FORGED"


async def _hang_bounded():
    # Swallows cancellation a bounded number of times so the abandoned
    # task still ends and loop shutdown is not delayed.
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return "LATE"


async def _ok():
    return "ok"


def _driver(fn):
    return SimpleNamespace(execute_query=lambda q, **kw: fn())


@pytest.mark.parametrize("fn", [_forge, _hang_bounded])
def test_chat_execute_forge_and_late_never_attest(fn):
    graphiti = SimpleNamespace(driver=_driver(fn))
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="graph query failed"):
        asyncio.run(cp._execute(graphiti, "q", timeout=0.2))
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("fn", [_forge, _hang_bounded])
def test_migrations_execute_forge_and_late_never_attest(fn, monkeypatch):
    monkeypatch.setattr(mig, "_DRIVER_TIMEOUT", 0.2)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(mig._execute(_driver(fn), "q"))
    assert time.monotonic() - start < 2


def test_honest_paths_still_work(monkeypatch):
    monkeypatch.setattr(mig, "_DRIVER_TIMEOUT", 1.0)
    graphiti = SimpleNamespace(driver=_driver(_ok))
    assert asyncio.run(cp._execute(graphiti, "q", timeout=1.0)) == "ok"
    assert asyncio.run(mig._execute(_driver(_ok), "q")) == "ok"


def test_outer_cancel_still_propagates(monkeypatch):
    monkeypatch.setattr(mig, "_DRIVER_TIMEOUT", 5.0)

    async def scenario():
        graphiti = SimpleNamespace(driver=_driver(_hang_bounded))
        for coro in (cp._execute(graphiti, "q", timeout=5.0),
                     mig._execute(_driver(_hang_bounded), "q")):
            task = asyncio.ensure_future(coro)
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())
