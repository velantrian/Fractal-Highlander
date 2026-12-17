"""simple_chat_agent hostile-logger must never mask chat/persist outcomes.

Probed 2026-12-17 (HOLES=10/10 on the persist-outcome sites, 13 raw
sites): raw logger calls let a hostile/broken logger raising
BaseException escape verbatim with its message -- crashing the persist
pipeline after the outcome was recorded, masking the erasure-fence and
core-error fallbacks, and losing a completed answer/summary at its
final info log. All 13 sites now go through _safe_log, mirroring
core.embeddings/core.memory_ops/api.jobs. Sync call, no await point:
no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest

import simple_chat_agent as sca

SECRET = "logger-secret-simple-chat"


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


class Honest:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def fn(*a, **k):
            self.calls.append((name, a, k))
        return fn


class FakeMemory:
    user_id = "probe-user"


def _agent():
    agent = object.__new__(sca.SimpleChatAgent)
    agent.memory = FakeMemory()
    return agent


@pytest.fixture(params=EXCS)
def hostile(request, monkeypatch):
    h = Hostile(request.param)
    monkeypatch.setattr(sca, "logger", h)
    return h


@pytest.mark.parametrize("status,level", [("persisted", "info"),
                                          ("failed", "error")])
def test_record_persist_outcome_survives_hostile_logger(hostile, status, level):
    _agent()._record_persist_outcome(
        "pid-1", {"status": status, "error": "x"}, "conv-1")
    assert hostile.calls == [level]


@pytest.mark.parametrize("level", ["debug", "info", "warning", "error"])
def test_safe_log_swallows_hostile_logger(hostile, level):
    sca._safe_log(level, "msg %s", "arg", extra={"k": "v"})
    assert hostile.calls == [level]


def test_honest_logger_still_called(monkeypatch):
    honest = Honest()
    monkeypatch.setattr(sca, "logger", honest)
    _agent()._record_persist_outcome(
        "pid-2", {"status": "persisted", "error": None}, "conv-2")
    assert len(honest.calls) == 1
    name, args, kwargs = honest.calls[0]
    assert name == "info"
    assert args == ("Persistence outcome persisted",)
    assert kwargs["extra"]["persist_id"] == "pid-2"
    assert kwargs["extra"]["persist_status"] == "persisted"


def test_no_raw_logger_calls():
    tree = ast.parse(Path(sca.__file__).read_text(encoding="utf-8"))
    raw = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name)
           and n.func.value.id == "logger"]
    assert raw == []
