"""Drain interruption mirror (2026-12-17 probe).

drain() only released its claims and signalled stranded background
tasks on CancelledError. A drain interrupted by KeyboardInterrupt /
SystemExit (or an internal failure) left sleepers running unsignalled
— orphaned background writes at shutdown — and leaked its claims
into an overlapping drain's counts. Any BaseException now mirrors
the cancellation path; a hostile logger cannot block the signalling.
"""

import asyncio

import pytest

from core import task_registry as tr
from core.task_registry import drain, pending_count, spawn


class _Boom(BaseException):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, _Boom])
async def test_interrupted_drain_signals_stranded(monkeypatch, exc):
    task = spawn(asyncio.sleep(60), name="probe-sleeper")

    async def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(tr, "_drain", boom)
    with pytest.raises(exc):
        await drain(timeout=0.01, cancel_grace=0.01)
    monkeypatch.undo()
    await asyncio.sleep(0.05)
    assert task.cancelled()
    assert pending_count() == 0
    # Pool released: a later honest drain starts clean.
    assert await drain(timeout=0.01, cancel_grace=0.01) == (0, 0)


@pytest.mark.asyncio
async def test_hostile_logger_cannot_block_signalling(monkeypatch):
    task = spawn(asyncio.sleep(60), name="probe-sleeper")

    async def boom(*args, **kwargs):
        raise KeyboardInterrupt

    def hostile_warning(*args, **kwargs):
        raise RuntimeError("logger down")

    monkeypatch.setattr(tr, "_drain", boom)
    monkeypatch.setattr(tr.logger, "warning", hostile_warning)
    with pytest.raises(KeyboardInterrupt):
        await drain(timeout=0.01, cancel_grace=0.01)
    monkeypatch.undo()
    await asyncio.sleep(0.05)
    assert task.cancelled()
    assert pending_count() == 0


@pytest.mark.asyncio
async def test_honest_drain_unchanged():
    spawn(asyncio.sleep(0.01), name="probe-quick")
    spawn(asyncio.sleep(60), name="probe-sleeper")
    finished, forced = await drain(timeout=0.2, cancel_grace=0.5)
    assert (finished, forced) == (1, 1)
    assert pending_count() == 0
