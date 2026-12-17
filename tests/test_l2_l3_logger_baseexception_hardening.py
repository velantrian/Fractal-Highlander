"""layers/l2_semantic + l3_fractal hostile logger must never mask outcomes.

Probed 2026-12-17 (HOLES=20/20): raw logger calls let a hostile/broken
logger raising BaseException escape verbatim with its message -- masking
a finished L2 build, the original driver error, the fail-closed L2 query
answer and L3's no-context None (the persisted-profile info site shares
the fix). All 6 sites now go through _safe_log, mirroring
core.memory_ops/api.jobs/knowledge.ingest. Sync call, no await point:
no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from layers import l2_semantic as l2
from layers import l3_fractal as l3

SECRET = "SECRET-LOGGER"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def __getattr__(self, name):
        def fn(*a, **k):
            self.calls.append(name)
            raise self.exc(SECRET)
        return fn


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_l2_build_success_not_masked(monkeypatch, exc):
    monkeypatch.setattr(l2, "logger", Hostile(exc))
    g = Mock()
    g.build_communities = AsyncMock(return_value=None)
    assert await l2.trigger_community_build(g, timeout_seconds=5) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_l2_build_failure_original_error_surfaces(monkeypatch, exc):
    monkeypatch.setattr(l2, "logger", Hostile(exc))
    g = Mock()
    g.build_communities = AsyncMock(side_effect=ValueError("driver down"))
    with pytest.raises(ValueError, match="driver down"):
        await l2.trigger_community_build(g, timeout_seconds=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_l2_query_failure_fail_closed_tuple(monkeypatch, exc):
    monkeypatch.setattr(l2, "logger", Hostile(exc))
    g = Mock()
    g.driver.execute_query = AsyncMock(side_effect=ValueError("driver down"))
    text, sources = await l2.get_l2_semantic_context_with_sources(g, "Entity")
    assert "unavailable" in text and sources == []


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_l3_no_context_none_not_masked(monkeypatch, exc):
    monkeypatch.setattr(l3, "logger", Hostile(exc))
    monkeypatch.setattr(
        l3, "get_l2_semantic_context_with_sources",
        AsyncMock(return_value=(None, [])))
    monkeypatch.setattr(
        l3, "read_erasure_state", AsyncMock(return_value=(0, None)))
    assert await l3.build_l3_profile(Mock(), "Entity") is None


@pytest.mark.asyncio
async def test_honest_logger_still_called(monkeypatch):
    calls = []
    honest = Mock()
    honest.info = lambda *a, **k: calls.append(a[0])
    monkeypatch.setattr(l2, "logger", honest)
    g = Mock()
    g.build_communities = AsyncMock(return_value=None)
    await l2.trigger_community_build(g, timeout_seconds=5)
    assert calls == ["Starting L2 community build...",
                     "L2 community build completed."]


def test_no_raw_logger_calls_in_l2_l3():
    root = Path(__file__).resolve().parent.parent
    for rel in ("layers/l2_semantic.py", "layers/l3_fractal.py"):
        tree = ast.parse((root / rel).read_text())
        raw = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name)
               and n.func.value.id == "logger"]
        assert raw == [], rel
