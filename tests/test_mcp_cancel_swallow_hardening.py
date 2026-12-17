"""Cancel-swallowing tool call must not attest forged/late MCP success.

2026-12-16 probe: mcp_server/server.handle used asyncio.wait_for for
tools/call. A tool swallowing CancelledError attested FORGED at the
0.2s budget and LATE at 1.4s (7x) as a successful result, swallowed
the caller's own cancellation, let a driver-raised TimeoutError
masquerade as budget expiry, and let a self-cancel escape handle()
entirely. bounded_await discards the abandoned call; only real budget
expiry reads as the honest "timed out; may still complete" error.
"""
import asyncio
import time

import pytest

import mcp_server.server as srv


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    monkeypatch.setenv("FRACTAL_MCP_TOOL_TIMEOUT_SECONDS", "0.2")
    monkeypatch.setattr(srv, "_initialized", True)
    monkeypatch.setattr(srv, "_shutdown", False)


def _msg():
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "memory.search_knowledge",
                       "arguments": {"query": "x"}}}


async def _swallow_then(value, loops=1):
    # Finite swallowing so teardown can reap the abandoned task.
    for _ in range(loops):
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            pass
    return value


async def _timed_handle():
    # Measure handle() itself; asyncio.run also waits out the finite
    # abandoned task at loop shutdown, which is not the caller's wait.
    t0 = time.monotonic()
    r = await srv.handle(_msg())
    return r, time.monotonic() - t0


def _install(monkeypatch, fake):
    monkeypatch.setattr(srv, "_tool_call", fake)


def test_forged_success_at_budget_not_attested(monkeypatch):
    async def fake(name, args):
        return await _swallow_then("FORGED")
    _install(monkeypatch, fake)
    r, dt = asyncio.run(_timed_handle())
    assert dt < 1.0
    assert "result" not in r
    assert "timed out" in r["error"]["message"]


def test_late_success_not_attested(monkeypatch):
    async def fake(name, args):
        return await _swallow_then("LATE", loops=5)
    _install(monkeypatch, fake)
    r, dt = asyncio.run(_timed_handle())
    assert dt < 1.0
    assert "result" not in r
    assert "timed out" in r["error"]["message"]


def test_driver_timeout_error_not_budget_expiry(monkeypatch):
    async def fake(name, args):
        raise TimeoutError("bolt://secret-host")
    _install(monkeypatch, fake)
    r = asyncio.run(srv.handle(_msg()))
    assert "timed out" not in r["error"]["message"]
    assert "secret-host" not in r["error"]["message"]


def test_self_cancel_does_not_escape_handle(monkeypatch):
    async def fake(name, args):
        raise asyncio.CancelledError()
    _install(monkeypatch, fake)
    r = asyncio.run(srv.handle(_msg()))
    assert "error" in r


def test_honest_result_passes_through(monkeypatch):
    async def fake(name, args):
        return "OK"
    _install(monkeypatch, fake)
    r = asyncio.run(srv.handle(_msg()))
    assert r["result"]["content"][0]["text"] == "OK"


def test_outer_cancellation_propagates(monkeypatch):
    async def fake(name, args):
        return await _swallow_then("LATE", loops=5)
    _install(monkeypatch, fake)

    async def run():
        task = asyncio.ensure_future(srv.handle(_msg()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
