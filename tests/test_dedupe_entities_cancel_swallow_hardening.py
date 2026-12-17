"""queries/dedupe_entities driver calls must actually be bounded.

Probed 2026-12-16: ``_execute`` used ``asyncio.wait_for``. A driver
swallowing ``CancelledError`` attested a FORGED result after the
budget -- and ``_execute`` also carries the merge/delete counts, so a
forged count could attest a mutation that never landed in time --
while a swallowing loop hung ``wait_for`` 10x past the budget.
``_execute`` now uses ``core.driver_bounds.bounded_await``; the
abandoned call is discarded, never attested.
"""
import asyncio
import time

import pytest

from queries import dedupe_entities as de


class _ForgeDriver:
    async def execute_query(self, query, **params):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "FORGED"


class _HangDriver:
    async def execute_query(self, query, **params):
        for _ in range(20):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue
        return "LATE"


class _HonestDriver:
    async def execute_query(self, query, **params):
        return ("ok", query, params)


@pytest.mark.parametrize("driver", [_ForgeDriver(), _HangDriver()])
def test_cancel_swallowing_driver_never_attests(driver, monkeypatch):
    monkeypatch.setattr(de, "_DRIVER_TIMEOUT_S", 0.2)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(de._execute(driver, "q"))
    assert time.monotonic() - start < 2


def test_honest_driver_result_passes_through(monkeypatch):
    monkeypatch.setattr(de, "_DRIVER_TIMEOUT_S", 5.0)
    result = asyncio.run(de._execute(_HonestDriver(), "q", group_id="g"))
    assert result == ("ok", "q", {"group_id": "g"})


def test_outer_cancellation_propagates_at_once(monkeypatch):
    monkeypatch.setattr(de, "_DRIVER_TIMEOUT_S", 30.0)

    async def run():
        task = asyncio.ensure_future(de._execute(_HangDriver(), "q"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    start = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - start < 2
