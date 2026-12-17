"""core/task_registry hostile-logger must never mask registry outcomes.

Probed 2026-12-17 (HOLES=4/5 direct + _on_done callback exception):
raw logger calls let a hostile/broken logger raising BaseException
escape verbatim with its message -- masking why spawn() refused work,
crashing pending_count() during prune, aborting drain() before it
could cancel/count background tasks, and killing the done-callback.
All 8 sites now go through _safe_log, mirroring core.memory_ops/
api.jobs. Sync call, no await point: no genuine cancellation is
swallowed.
"""
import asyncio
from pathlib import Path

import pytest

from core import task_registry as tr


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def raiser(*a, **k):
            raise self.exc("SECRET")
        return raiser


@pytest.mark.parametrize("exc", EXCS)
def test_spawn_refusal_not_masked(monkeypatch, exc):
    monkeypatch.setattr(tr, "logger", Hostile(exc))

    class BadCoro:
        def close(self):
            raise Boom("close")

    with pytest.raises(TypeError):
        tr.spawn(BadCoro())  # type: ignore[arg-type]


@pytest.mark.parametrize("exc", EXCS)
def test_prune_pending_count_survives(monkeypatch, exc):
    async def mk():
        async def s():
            await asyncio.sleep(60)
        return asyncio.create_task(s())

    loop = asyncio.new_event_loop()
    task = loop.run_until_complete(mk())
    loop.close()
    tr._tasks.add(task)
    monkeypatch.setattr(tr, "logger", Hostile(exc))
    try:
        assert tr.pending_count() == 0
    finally:
        tr._tasks.discard(task)


@pytest.mark.parametrize("exc", EXCS)
def test_drain_cancel_survives(monkeypatch, exc):
    monkeypatch.setattr(tr, "logger", Hostile(exc))

    async def case():
        async def s():
            await asyncio.sleep(60)
        tr.spawn(s(), name="sleeper")
        return await tr.drain(timeout=0.01, cancel_grace=0.01)

    assert asyncio.run(case()) == (0, 1)


@pytest.mark.parametrize("exc", EXCS)
def test_drain_self_survives(monkeypatch, exc):
    monkeypatch.setattr(tr, "logger", Hostile(exc))

    async def case():
        async def inner():
            return await tr.drain(timeout=0.01)
        return await tr.spawn(inner(), name="self")

    assert asyncio.run(case()) == (0, 0)


@pytest.mark.parametrize("exc", EXCS)
def test_on_done_callback_survives(monkeypatch, exc):
    monkeypatch.setattr(tr, "logger", Hostile(exc))
    errors = []

    async def case():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda l, ctx: errors.append(ctx))

        async def f():
            raise ValueError("x")
        task = tr.spawn(f(), name="failer")
        with pytest.raises(ValueError):
            await task
        await asyncio.sleep(0.05)

    asyncio.run(case())
    assert errors == []


def test_no_raw_logger_sites():
    src = Path(tr.__file__).read_text(encoding="utf-8")
    body = src.split("def _safe_log", 1)[1].split("\n\n", 1)[1]
    assert "logger." not in body
