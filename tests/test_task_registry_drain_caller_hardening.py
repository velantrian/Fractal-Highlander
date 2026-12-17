"""Drain caller semantics (2026-12-16 probe).

A registered background task calling drain() waited the full timeout
on itself, then cancelled itself: the counts were lost and the grace
wait for every other task aborted. An externally cancelled drain left
pending tasks with no cancellation signal at all (orphaned writes).
"""

import asyncio
import time

import pytest

from core.task_registry import drain, pending_count, spawn


@pytest.mark.asyncio
async def test_self_drain_returns_immediately_without_cancelling_caller():
    async def self_drainer():
        started = time.perf_counter()
        result = await drain(timeout=5.0, cancel_grace=5.0)
        return result, time.perf_counter() - started

    task = spawn(self_drainer(), name="probe-self-drain")
    result, elapsed = await asyncio.wait_for(task, 2)
    assert result == (0, 0)
    assert elapsed < 1.0
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_self_drain_still_drains_other_tasks():
    async def child():
        await asyncio.sleep(0.05)
        return "done"

    async def stubborn():
        await asyncio.sleep(10)

    spawn(child(), name="probe-child")
    stubborn_task = spawn(stubborn(), name="probe-stubborn")

    async def self_drainer():
        return await drain(timeout=0.2, cancel_grace=0.5)

    task = spawn(self_drainer(), name="probe-self-drain")
    finished, forced = await asyncio.wait_for(task, 3)
    assert (finished, forced) == (1, 1)
    assert stubborn_task.done()
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_externally_cancelled_drain_signals_pending_tasks():
    started = asyncio.Event()

    async def sleeper():
        started.set()
        try:
            await asyncio.sleep(10)
            return "slept"
        except asyncio.CancelledError:
            return "signalled"

    task = spawn(sleeper(), name="probe-sleeper")
    await started.wait()
    drain_task = asyncio.ensure_future(drain(timeout=10.0))
    await asyncio.sleep(0.05)
    drain_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drain_task
    # The pending task received the signal instead of being orphaned.
    assert await asyncio.wait_for(task, 2) == "signalled"
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_unregistered_caller_drain_unchanged():
    async def child():
        await asyncio.sleep(0.02)

    spawn(child(), name="probe-child")
    assert await drain(timeout=1.0) == (1, 0)
    assert pending_count() == 0
