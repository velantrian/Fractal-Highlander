"""app.py health/diagnostics + main.py cmd_clear driver queries bounded.

2026-12-16 probe: all three awaited execute_query raw -- a hanging
driver hung /health, diagnostics and the destructive clear forever, one
swallowing CancelledError attested a forged healthy/diagnostic result
and printed "Graph cleared" for a delete that never landed in time, a
driver TimeoutError leaked its bolt URI (diagnostics/clear), and a
self-cancel masqueraded as outer cancellation. Now all three go
through bounded_await: abandoned replies discarded, never attested;
only real expiry reads as timeout; failures leak nothing. A timed-out
clear is unknown/reconcile, never attested as cleared.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import app
import main as cli

SECRET = "bolt://user:secretpw@secret-host"
FORGED = {"ok": 1, "entity_name": "FORGED", "entity_summary": "x",
          "mention_count": 1, "episodes": []}
REAL = {"ok": 1, "entity_name": "Real", "entity_summary": "s",
        "mention_count": 2, "episodes": [{"uuid": "u1"}]}


@pytest.fixture(autouse=True)
def _small_budgets(monkeypatch):
    monkeypatch.setattr(app, "_HEALTH_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app, "_DIAGNOSTICS_TIMEOUT_SECONDS", 0.2)
    orig = cli.bounded_await

    async def shrunk(awaitable, timeout):
        return await orig(awaitable, 0.2)

    monkeypatch.setattr(cli, "bounded_await", shrunk)


def _graphiti(mode):
    async def execute_query(cypher, **params):
        if mode == "hang":
            await asyncio.sleep(30)
        elif mode == "forge":
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0.3)
            return SimpleNamespace(records=[FORGED])
        elif mode == "timeout_secret":
            raise TimeoutError(SECRET)
        elif mode == "self_cancel":
            raise asyncio.CancelledError()
        return SimpleNamespace(records=[REAL])

    g = SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query),
                        built=False)

    async def build():
        g.built = True

    g.build_indices_and_constraints = build
    return g


def _install(monkeypatch, mode):
    g = _graphiti(mode)

    async def dep():
        return g

    monkeypatch.setattr(app, "get_graphiti_dep", dep)
    monkeypatch.setattr(cli, "ensure_graphiti", dep)

    async def mig(_g):
        return {}

    monkeypatch.setattr(cli, "apply_migrations", mig)
    return g


@pytest.mark.parametrize("mode", ["hang", "forge", "timeout_secret",
                                  "self_cancel"])
def test_health_failure_is_503_never_forged_healthy(monkeypatch, mode):
    _install(monkeypatch, mode)
    t0 = time.monotonic()
    resp = asyncio.run(app.health_check())
    assert time.monotonic() - t0 < 1.0
    assert resp.status_code == 503
    assert json.loads(resp.body)["status"] == "unhealthy"
    assert SECRET.encode() not in resp.body


def test_health_ok_still_200(monkeypatch):
    _install(monkeypatch, "ok")
    resp = asyncio.run(app.health_check())
    assert resp.status_code == 200
    assert json.loads(resp.body)["status"] == "healthy"


@pytest.mark.parametrize("mode,status", [("hang", 504), ("forge", 504),
                                         ("timeout_secret", 502),
                                         ("self_cancel", 502)])
def test_diagnostics_failure_is_clean_http_error(monkeypatch, mode, status):
    _install(monkeypatch, mode)
    t0 = time.monotonic()
    with pytest.raises(HTTPException) as ei:
        asyncio.run(app.diagnose_memory_conflicts("Real"))
    assert time.monotonic() - t0 < 1.0
    assert ei.value.status_code == status
    assert SECRET not in ei.value.detail
    assert "FORGED" not in ei.value.detail


def test_diagnostics_ok_still_returns_entities(monkeypatch):
    _install(monkeypatch, "ok")
    out = asyncio.run(app.diagnose_memory_conflicts("Real"))
    assert out["entities_found"][0]["name"] == "Real"


@pytest.mark.parametrize("mode", ["hang", "forge", "timeout_secret",
                                  "self_cancel"])
def test_clear_failure_never_attests_cleared(monkeypatch, capsys, mode):
    g = _install(monkeypatch, mode)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(cli.cmd_clear(
            SimpleNamespace(confirm="CLEAR_ALL_MEMORY")))
    assert time.monotonic() - t0 < 1.0
    assert SECRET not in str(ei.value)
    assert "Graph cleared" not in capsys.readouterr().out
    assert g.built is False  # indices/migrations never ran


def test_clear_ok_still_clears(monkeypatch, capsys):
    g = _install(monkeypatch, "ok")
    asyncio.run(cli.cmd_clear(SimpleNamespace(confirm="CLEAR_ALL_MEMORY")))
    assert "Graph cleared" in capsys.readouterr().out
    assert g.built is True
