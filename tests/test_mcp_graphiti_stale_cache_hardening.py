"""MCP must not serve a stale Graphiti after identity rotation/reset/close.

2026-12-16 probe: mcp_server.server._get_graphiti cached the raw Graphiti
forever and never re-asked get_graphiti_client(), bypassing its
NEO4J_*/OPENAI_*/GRAPHITI_* identity refusal. After rotation, reset/
force_new or close, MCP kept reading/writing through the previous
database and credential while app.py/main.py refused or switched.
_get_graphiti now re-asks on every call (ensure_ready is a fast path
once ready); the cache is a mirror, and an explicitly injected
_graphiti (integration tests, no recorded wrapper) stays a seam.
"""
import asyncio

import pytest

import mcp_server.server as srv


class _Client:
    def __init__(self, fail=False):
        self.fail = fail
        self.ready_calls = 0
        self.raw = object()

    async def ensure_ready(self):
        self.ready_calls += 1
        if self.fail:
            raise RuntimeError("init failed")
        return self.raw


@pytest.fixture()
def env(monkeypatch):
    state = {"client": _Client(), "raise": None}

    def fake_get():
        if state["raise"] is not None:
            raise state["raise"]
        return state["client"]

    monkeypatch.setattr(srv, "get_graphiti_client", fake_get)
    monkeypatch.setattr(srv, "_graphiti", None)
    monkeypatch.setattr(srv, "_graphiti_client", None)
    return state


def _get():
    return asyncio.run(srv._get_graphiti())


def test_first_and_repeat_same_identity(env):
    first = _get()
    assert first is env["client"].raw
    assert _get() is first


def test_identity_rotation_refused_not_stale(env):
    _get()
    env["raise"] = RuntimeError("identity changed")
    with pytest.raises(RuntimeError, match="identity changed"):
        _get()


def test_rotation_back_recovers(env):
    first = _get()
    env["raise"] = RuntimeError("identity changed")
    with pytest.raises(RuntimeError):
        _get()
    env["raise"] = None
    assert _get() is first


def test_reset_replacement_wrapper_served(env):
    first = _get()
    env["client"] = _Client()  # reset/force_new replaced the singleton
    assert _get() is env["client"].raw
    assert _get() is not first


def test_close_reinit_reconsults_ensure_ready(env):
    _get()
    env["client"].raw = object()  # re-initialized after close
    before = env["client"].ready_calls
    assert _get() is env["client"].raw
    assert env["client"].ready_calls > before


def test_failed_reinit_never_attests_stale(env):
    _get()
    env["client"].fail = True
    with pytest.raises(RuntimeError, match="init failed"):
        _get()
    env["client"].fail = False
    assert _get() is env["client"].raw


def test_missing_env_after_cache_refused(env):
    _get()
    env["raise"] = RuntimeError("ENV vars NEO4J_URI/USER/PASSWORD are required")
    with pytest.raises(RuntimeError, match="required"):
        _get()


def test_explicit_injection_seam_preserved(env, monkeypatch):
    injected = object()
    monkeypatch.setattr(srv, "_graphiti", injected)
    monkeypatch.setattr(srv, "_graphiti_client", None)
    env["raise"] = RuntimeError("no env in integration")
    assert _get() is injected


def test_production_cache_records_wrapper(env):
    _get()
    assert srv._graphiti_client is env["client"]
    assert srv._graphiti is env["client"].raw
