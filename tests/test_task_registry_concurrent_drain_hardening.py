"""Concurrent drain counting (2026-12-16 probe).

Two overlapping drains each reported the same task: forced summed to
2 for one cancelled sleeper, finished summed to 2 for one quick task,
and with staggered timeouts the longer drain relabelled the shorter
drain's forced cancel as its own clean finish. Overlapping drains now
share a claim pool (claimed at cancel time, released when the last
overlapping drain on the loop ends), so their counts are disjoint.
"""

import asyncio

import pytest

from core.task_registry import drain, pending_count, spawn


@pytest.mark.asyncio
async def test_concurrent_drains_count_forced_once():
    spawn(asyncio.sleep(60), name="probe-sleeper")
    a, b = await asyncio.gather(
        drain(timeout=0.1, cancel_grace=0.5),
        drain(timeout=0.1, cancel_grace=0.5),
    )
    assert a[1] + b[1] == 1
    assert a[0] + b[0] == 0
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_concurrent_drains_count_finished_once():
    spawn(asyncio.sleep(0.05), name="probe-quick")
    a, b = await asyncio.gather(
        drain(timeout=2, cancel_grace=0.5),
        drain(timeout=2, cancel_grace=0.5),
    )
    assert a[0] + b[0] == 1
    assert a[1] + b[1] == 0


@pytest.mark.asyncio
async def test_staggered_drain_does_not_relabel_forced_as_finished():
    spawn(asyncio.sleep(60), name="probe-sleeper")
    short = asyncio.create_task(drain(timeout=0.1, cancel_grace=0.5))
    long = asyncio.create_task(drain(timeout=5, cancel_grace=0.5))
    a, b = await asyncio.gather(short, long)
    assert a[1] + b[1] == 1
    assert a[0] + b[0] == 0


@pytest.mark.asyncio
async def test_sequential_drain_after_concurrent_starts_clean():
    spawn(asyncio.sleep(60), name="probe-sleeper")
    await asyncio.gather(
        drain(timeout=0.1, cancel_grace=0.5),
        drain(timeout=0.1, cancel_grace=0.5),
    )
    assert await drain(timeout=0.1, cancel_grace=0.2) == (0, 0)
    # A fresh task after the pool released is counted normally again.
    spawn(asyncio.sleep(60), name="probe-sleeper-2")
    assert await drain(timeout=0.1, cancel_grace=0.5) == (0, 1)


@pytest.mark.asyncio
async def test_cancelled_drain_releases_claims_to_overlapping_drain():
    async def stubborn():
        # Swallow the first cancel so the short drain is still inside
        # its grace wait (claim already taken) when it is cancelled.
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(60)

    spawn(stubborn(), name="probe-stubborn")
    short = asyncio.create_task(drain(timeout=0.1, cancel_grace=5))
    long = asyncio.create_task(drain(timeout=5, cancel_grace=0.5))
    await asyncio.sleep(0.2)  # short drain has claimed + cancelled
    short.cancel()
    with pytest.raises(asyncio.CancelledError):
        await short
    finished, forced = await long
    assert (finished, forced) == (0, 1)
