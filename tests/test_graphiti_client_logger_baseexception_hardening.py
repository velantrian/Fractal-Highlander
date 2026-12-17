"""core/graphiti_client hostile-logger must never block replacement.

Probed 2026-12-17 (HOLES=4/5 arms escaped verbatim with the logger's
message; the scheduled-close arm died as a task exception): all 6 raw
logger sites in _close_client_best_effort now go through _safe_log,
mirroring core.embeddings/core.memory_ops. Sync call, no await point:
no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest

from core import graphiti_client as gc

SECRET = "logger-probe-secret-0620"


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


@pytest.fixture(params=EXCS)
def hostile(request, monkeypatch):
    h = Hostile(request.param)
    monkeypatch.setattr(gc, "logger", h)
    return h


def test_close_property_arm(hostile):
    class Prop:
        @property
        def close(self):
            raise RuntimeError("x")
    gc._close_client_best_effort(Prop())
    assert hostile.calls == ["warning"]


def test_sync_close_raise_arm(hostile):
    class Sync:
        def close(self):
            raise RuntimeError("x")
    gc._close_client_best_effort(Sync())
    assert hostile.calls == ["warning"]


def test_non_coroutine_arm(hostile):
    class NonCoro:
        def close(self):
            return 42
    gc._close_client_best_effort(NonCoro())
    assert hostile.calls == ["warning"]


def test_async_no_loop_arm(hostile):
    class Async:
        async def close(self):
            raise RuntimeError("x")
    gc._close_client_best_effort(Async())
    assert hostile.calls == ["warning"]


def test_async_scheduled_arm(hostile):
    class Async:
        async def close(self):
            raise RuntimeError("x")

    async def run():
        gc._close_client_best_effort(Async())
        await asyncio.sleep(0.1)
    asyncio.run(run())  # no task exception escapes into the loop
    assert hostile.calls == ["warning"]


def test_no_raw_logger_calls_remain():
    src = Path(gc.__file__).read_text()
    tree = ast.parse(src)
    raw = [n.lineno for n in ast.walk(tree)
           if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name)
           and n.func.value.id == "logger"]
    assert raw == []
