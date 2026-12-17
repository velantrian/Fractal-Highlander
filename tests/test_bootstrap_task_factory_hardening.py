"""Bootstrap task-factory hardening (2026-12-16 probe).

_await_until wrapped the client's coroutine with ensure_future, which
honours loop.set_task_factory(). A foreign client installing a factory
during its synchronous ensure_ready() phase got a Task subclass whose
forged result() attested a graph the coroutine never produced (even
after it raised, or returned a scalar), hung the gate synchronously
past its deadline, whose forged cancel() let timed-out work survive,
and whose deaf add_done_callback() lost an honest ready. The gate now
constructs an exact asyncio.Task directly, bypassing the factory.
"""
import asyncio
import time
import types

import pytest

from core import bootstrap

GRAPH = types.SimpleNamespace(name="real-graph")
FORGED = types.SimpleNamespace(name="forged-graph")


def _install(loop, cls):
    loop.set_task_factory(lambda l, coro, context=None: cls(coro, loop=l))


class _ForgedResult(asyncio.Task):
    def result(self):
        return FORGED


@pytest.mark.asyncio
async def test_forged_result_after_raise_not_attested(monkeypatch):
    loop = asyncio.get_running_loop()

    class _C:
        def ensure_ready(self):
            _install(loop, _ForgedResult)

            async def _c():
                raise RuntimeError("bolt://secret-cred")
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    try:
        with pytest.raises(RuntimeError, match="did not become ready") as exc:
            await bootstrap.ensure_graphiti_ready()
        assert "secret" not in str(exc.value)
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_forged_result_does_not_bypass_scalar_reject(monkeypatch):
    loop = asyncio.get_running_loop()

    class _C:
        def ensure_ready(self):
            _install(loop, _ForgedResult)

            async def _c():
                return "ready"
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    try:
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_hanging_forged_result_never_called(monkeypatch):
    loop = asyncio.get_running_loop()

    class _HangingResult(asyncio.Task):
        def result(self):
            time.sleep(2.0)
            return FORGED

    class _C:
        async def _ready(self):
            return GRAPH

        def ensure_ready(self):
            _install(loop, _HangingResult)
            return self._ready()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    started = time.monotonic()
    try:
        assert await bootstrap.ensure_graphiti_ready() is GRAPH
        assert time.monotonic() - started < 1.0
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_forged_cancel_does_not_save_timed_out_work(monkeypatch):
    loop = asyncio.get_running_loop()
    cancelled = []

    class _ForgedCancel(asyncio.Task):
        def cancel(self, *args, **kwargs):
            return True

    class _C:
        def ensure_ready(self):
            _install(loop, _ForgedCancel)

            async def _c():
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise
                return GRAPH
            return _c()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    try:
        with pytest.raises(TimeoutError, match="in time"):
            await bootstrap.ensure_graphiti_ready()
        for _ in range(50):
            if cancelled:
                break
            await asyncio.sleep(0.01)
        assert cancelled, "timed-out coroutine was never really cancelled"
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_deaf_task_does_not_lose_honest_ready(monkeypatch):
    loop = asyncio.get_running_loop()

    class _DeafTask(asyncio.Task):
        def add_done_callback(self, cb, *, context=None):
            pass

    class _C:
        def ensure_ready(self):
            _install(loop, _DeafTask)

            async def _c():
                return GRAPH
            return _c()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    try:
        assert await bootstrap.ensure_graphiti_ready() is GRAPH
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_outer_cancel_propagates_despite_hostile_factory(monkeypatch):
    loop = asyncio.get_running_loop()
    cancelled = []

    class _ForgedCancel(asyncio.Task):
        def cancel(self, *args, **kwargs):
            return True

    class _C:
        def ensure_ready(self):
            _install(loop, _ForgedCancel)

            async def _c():
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise
                return GRAPH
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    gate = asyncio.create_task(bootstrap.ensure_graphiti_ready())
    try:
        await asyncio.sleep(0.05)
        gate.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(gate), timeout=2)
        for _ in range(50):
            if cancelled:
                break
            await asyncio.sleep(0.01)
        assert cancelled
    finally:
        loop.set_task_factory(None)


@pytest.mark.asyncio
async def test_controls_honest_paths_unchanged(monkeypatch):
    loop = asyncio.get_running_loop()

    class _Honest:
        async def ensure_ready(self):
            return GRAPH

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Honest())
    assert await bootstrap.ensure_graphiti_ready() is GRAPH

    # A benign tracing-style factory subclass: honest ready still flows
    # (the gate bypasses the factory rather than rejecting the client).
    class _BenignTask(asyncio.Task):
        pass

    class _HonestFactory:
        def ensure_ready(self):
            _install(loop, _BenignTask)

            async def _c():
                return GRAPH
            return _c()

    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _HonestFactory())
    try:
        assert await bootstrap.ensure_graphiti_ready() is GRAPH
    finally:
        loop.set_task_factory(None)

    class _Scalar:
        async def ensure_ready(self):
            return "ready"

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Scalar())
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
