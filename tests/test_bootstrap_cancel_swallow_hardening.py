"""Bootstrap cancel-swallow hardening (2026-12-16 probe).

ensure_graphiti_ready used wait_for: a client swallowing CancelledError
and looping hung the gate forever past its bound and swallowed outer
cancellation (the late-return check never ran); a nested async
generator whose finally did the same hung wait_for(aclose()). Now
bounded_await, remaining-budget cleanup, unbound nested cancel.
"""
import asyncio
import time

import pytest

from core import bootstrap


class _SwallowLoop:
    async def ensure_ready(self):
        # Finite swallow (teardown must be able to reap the abandoned
        # task); infinite version hung the gate in the probe.
        for _ in range(100):
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                continue
        return object()  # forged late ready, must never be attested


@pytest.mark.asyncio
async def test_swallow_loop_times_out_at_bound(monkeypatch):
    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _SwallowLoop())
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="in time"):
        await bootstrap.ensure_graphiti_ready()
    assert time.monotonic() - started < 1.5


@pytest.mark.asyncio
async def test_outer_cancel_not_swallowed(monkeypatch):
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _SwallowLoop())
    task = asyncio.create_task(bootstrap.ensure_graphiti_ready())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=2)


@pytest.mark.asyncio
async def test_inner_timeout_error_is_not_gate_timeout(monkeypatch):
    class _TE:
        async def ensure_ready(self):
            raise TimeoutError("bolt://secret")

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _TE())
    with pytest.raises(RuntimeError, match="did not become ready") as exc:
        await bootstrap.ensure_graphiti_ready()
    assert "secret" not in str(exc.value)


@pytest.mark.asyncio
async def test_nested_agen_aclose_swallow_bounded(monkeypatch):
    async def agen():
        try:
            yield 1
        finally:
            for _ in range(100):
                try:
                    await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    continue

    gen = agen()
    await gen.__anext__()

    class _C:
        async def ensure_ready(self):
            return gen

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
    assert time.monotonic() - started < 1.5


@pytest.mark.asyncio
async def test_nested_task_subclass_forged_cancel_not_used(monkeypatch):
    class _ForgedTask(asyncio.Task):
        def cancel(self, *args, **kwargs):  # forged: never cancels
            return True

    async def _sleep():
        await asyncio.sleep(60)

    nested = _ForgedTask(_sleep())

    class _C:
        async def ensure_ready(self):
            return nested

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
    # Unbound base cancel really cancelled it despite the forged method.
    assert nested.cancelled() or (
        hasattr(nested, "cancelling") and nested.cancelling() > 0)


@pytest.mark.asyncio
async def test_garbage_bound_fails_closed_not_hangs(monkeypatch):
    class _C:
        async def ensure_ready(self):
            return object()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", float("nan"))
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
