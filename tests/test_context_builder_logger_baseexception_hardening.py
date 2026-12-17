"""context_builder hostile-logger must never mask fail-closed None.

Probed 2026-12-17 (HOLES=30/30, twice identical): all six raw
logger.error calls in queries/context_builder.py let a hostile/broken
logger raising KeyboardInterrupt/SystemExit/custom BaseException/
RuntimeError/CancelledError escape verbatim with its message --
replacing every fail-closed None of build_agent_context (non-string
or too-long entity, unavailable canonical group ids, search failure,
missing driver, bulk-fetch failure); a logger-raised CancelledError
also impersonated genuine outer cancellation. All sites now go
through _safe_log, mirroring core.safe_graphiti/core.memory_ops. The
logger call is sync with no await point, so no genuine cancellation
is swallowed.
"""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from queries import context_builder as cb


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "probe-secret-xyz"


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def _go(self, *args, **kwargs):
        raise self.exc(SECRET)

    debug = info = warning = error = _go


def _edge():
    return SimpleNamespace(
        source_node_uuid="aaaaaaaa-1111-1111-1111-111111111111",
        target_node_uuid="bbbbbbbb-2222-2222-2222-222222222222",
        relationship_type="RELATES_TO", group_id="personal",
        deleted=None, erasure_quarantined=None, erasure_quarantine=None,
        invalid_at=None, expired_at=None, valid_at=None, attributes={})


class _SearchFail:
    driver = object()

    async def search_(self, **kwargs):
        raise RuntimeError("search down")


class _NoDriver:
    driver = None
    _driver = None

    async def search_(self, **kwargs):
        return SimpleNamespace(edges=[_edge()])


class _FetchFailDriver:
    async def execute_query(self, *args, **kwargs):
        raise RuntimeError("fetch down")


class _FetchFail:
    driver = _FetchFailDriver()

    async def search_(self, **kwargs):
        return SimpleNamespace(edges=[_edge()])


@pytest.mark.parametrize("exc", EXCS)
def test_non_string_entity_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    assert asyncio.run(cb.build_agent_context(None, 123)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_too_long_entity_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    assert asyncio.run(
        cb.build_agent_context(None, "x" * 10001)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_group_ids_unavailable_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    monkeypatch.setattr(cb, "_context_group_ids", lambda: None)
    assert asyncio.run(cb.build_agent_context(None, "Ada")) is None


@pytest.mark.parametrize("exc", EXCS)
def test_search_failure_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    assert asyncio.run(
        cb.build_agent_context(_SearchFail(), "Ada")) is None


@pytest.mark.parametrize("exc", EXCS)
def test_missing_driver_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    assert asyncio.run(
        cb.build_agent_context(_NoDriver(), "Ada")) is None


@pytest.mark.parametrize("exc", EXCS)
def test_bulk_fetch_failure_none_stands(monkeypatch, exc):
    monkeypatch.setattr(cb, "logger", Hostile(exc))
    assert asyncio.run(
        cb.build_agent_context(_FetchFail(), "Ada")) is None


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def error(self, *args, **kwargs):
            calls.append(args)

    monkeypatch.setattr(cb, "logger", Honest())
    assert asyncio.run(cb.build_agent_context(None, 123)) is None
    assert calls and "non-empty string" in calls[0][0]


def test_no_raw_logger_calls_left():
    tree = ast.parse(Path(cb.__file__).read_text())
    raw = [node for node in ast.walk(tree)
           if isinstance(node, ast.Call)
           and isinstance(node.func, ast.Attribute)
           and isinstance(node.func.value, ast.Name)
           and node.func.value.id == "logger"]
    assert raw == []
