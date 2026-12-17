"""Task registry spawn speed + cross-thread count (2026-12-16 probe).

Reproduced: spawn() called _prune_dead() -- a full registry scan --
on every spawn, O(n^2) to fill (4000 spawns 1.7s vs 0.012s bare
create_task; ~10s synchronous event-loop block at the 10_000 cap).
_done callback already discards finished tasks; pruning only matters
for closed-loop stranded tasks, i.e. near the cap / on count/drain.
pending_count() from another thread crashed with RuntimeError
("Set changed size during iteration") while the loop spawned.
"""
import asyncio
import threading

import pytest

from core import task_registry as tr


@pytest.mark.asyncio
async def test_spawn_does_not_scan_registry_every_time(monkeypatch):
    calls = []
    real = tr._prune_dead
    monkeypatch.setattr(tr, "_prune_dead",
                        lambda: (calls.append(1), real())[1])
    tasks = [tr.spawn(asyncio.sleep(60), name="probe") for _ in range(2000)]
    try:
        assert len(calls) <= 3
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_spawn_at_cap_prunes_stranded_before_refusing(monkeypatch):
    monkeypatch.setattr(tr, "MAX_PENDING_TASKS", 5)
    done = []
    for _ in range(5):
        t = asyncio.create_task(asyncio.sleep(0))
        done.append(t)
    await asyncio.gather(*done)
    tr._tasks.update(done)  # stranded done tasks, no callback ran for them
    try:
        task = tr.spawn(asyncio.sleep(0), name="probe")
        await task
    finally:
        tr._tasks.difference_update(done)


@pytest.mark.asyncio
async def test_pending_count_from_other_thread_never_crashes():
    errors = []
    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            try:
                tr.pending_count()
            except BaseException as exc:  # noqa: BLE001 - record, assert below
                errors.append(exc)
                return

    thread = threading.Thread(target=hammer)
    thread.start()
    try:
        for _ in range(30):
            tasks = [tr.spawn(asyncio.sleep(0), name="probe")
                     for _ in range(200)]
            await asyncio.gather(*tasks)
    finally:
        stop.set()
        thread.join(timeout=10)
    assert errors == []
