"""memory_ops hostile-logger must never mask retrieval outcomes.

Probed 2026-12-17 (HOLES=15/15): all three raw logger calls in
core/memory_ops.py let a hostile/broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError/
CancelledError escape verbatim with its message -- a partial-scope
search result, a finished search and the fail-closed recall-telemetry
note ("telemetry must never break retrieval") all became the
logger's own exception. All sites now go through _safe_log, mirroring
core.llm/core.authorship/core.datetime_utils. The logger call is
sync with no await point, so no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import memory_ops as mo


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "SECRET-LEAK-0553"


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def warning(self, *a, **k):
        raise self.exc(SECRET)

    def debug(self, *a, **k):
        raise self.exc(SECRET)

    def info(self, *a, **k):
        raise self.exc(SECRET)

    def error(self, *a, **k):
        raise self.exc(SECRET)


def _empty():
    return SimpleNamespace(
        episodes=[], entities=[], edges=[], communities=[],
        episode_scores=[], entity_scores=[], edge_scores=[],
        community_scores=[])


def _ops():
    ops = object.__new__(mo.MemoryOps)
    ops.graphiti = SimpleNamespace()
    ops.user_id = "velan"
    return ops


@pytest.mark.parametrize("exc", EXCS)
def test_failed_scope_partial_result_survives_hostile_logger(exc, monkeypatch):
    monkeypatch.setattr(mo, "logger", Hostile(exc))
    ops = _ops()

    async def scope(query, scope_name, filt):
        if scope_name == "bad":
            raise ValueError("scope down")
        return _empty()

    ops._search_scope = scope
    result = asyncio.run(ops.search_memory(
        "hello world", scopes=["velan", "bad"]))
    assert "bad" in list(result.failed_scopes)


@pytest.mark.parametrize("exc", EXCS)
def test_finished_search_survives_hostile_logger(exc, monkeypatch):
    monkeypatch.setattr(mo, "logger", Hostile(exc))
    ops = _ops()

    async def scope(query, scope_name, filt):
        return _empty()

    ops._search_scope = scope
    result = asyncio.run(ops.search_memory("hello world", scopes=["velan"]))
    assert list(result.failed_scopes) == []


@pytest.mark.parametrize("exc", EXCS)
def test_telemetry_failure_note_survives_hostile_logger(exc, monkeypatch):
    monkeypatch.setattr(mo, "logger", Hostile(exc))
    ops = _ops()
    episode = {"uuid": "ep-1", "content": "hello memory",
               "source_description": "chat_turn"}
    fake_result = SimpleNamespace(
        episodes=[episode], entities=[], edges=[], communities=[],
        failed_scopes=[], truncated=False)

    async def fake_search(*a, **k):
        return fake_result

    ops.search_memory = fake_search

    async def bad_recall(*a, **k):
        raise ValueError("telemetry down")

    monkeypatch.setattr(mo, "record_recall", bad_recall)
    result = asyncio.run(ops.build_context_for_query("hello world"))
    assert "ep-1" in list(result.source_ids)


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def warning(self, *a, **k):
            calls.append(("warning", a))

        def debug(self, *a, **k):
            calls.append(("debug", a, k))

    monkeypatch.setattr(mo, "logger", Honest())
    ops = _ops()

    async def scope(query, scope_name, filt):
        if scope_name == "bad":
            raise ValueError("scope down")
        return _empty()

    ops._search_scope = scope
    asyncio.run(ops.search_memory("hello world", scopes=["velan", "bad"]))
    levels = [c[0] for c in calls]
    assert "warning" in levels and "debug" in levels


def test_no_raw_logger_calls_remain():
    tree = ast.parse(Path(mo.__file__).read_text(encoding="utf-8"))
    raw = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logger"
                and node.func.attr in {"warning", "error", "info",
                                       "debug", "exception", "critical"}):
            # the single call inside _safe_log goes via getattr, so any
            # direct logger.<level>(...) here is a regression
            raw.append(node.lineno)
    assert raw == []
