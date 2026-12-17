"""rate_limit_retry hostile-logger must never mask retry outcomes.

Probed 2026-12-17 (HOLES=20/20): all four raw logger calls in
core/rate_limit_retry.py let a hostile/broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError/
CancelledError escape verbatim with its message -- replacing the
original rate-limit error on the max-attempts and sleep-budget
paths, and killing the retry itself on the sleeping-warning and
callback-error paths. All sites now go through _emit_log (named so
because _safe_log in this module is the text sanitizer), mirroring
core.memory_ops/core.task_registry. The logger call is sync with no
await point, so no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest
from graphiti_core.llm_client.errors import RateLimitError as GRL

from core import rate_limit_retry as rl


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "SECRET-LOGGER-MSG"


class Hostile:
    def __init__(self, exc, only):
        self.exc = exc
        self.only = only
        self.calls = []

    def _go(self, level, *args, **kwargs):
        self.calls.append(level)
        if level == self.only:
            raise self.exc(SECRET)

    def debug(self, *a, **k):
        self._go("debug", *a, **k)

    def info(self, *a, **k):
        self._go("info", *a, **k)

    def warning(self, *a, **k):
        self._go("warning", *a, **k)

    def error(self, *a, **k):
        self._go("error", *a, **k)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_max_attempts_preserves_rate_limit_error(monkeypatch, exc):
    monkeypatch.setattr(rl, "logger", Hostile(exc, only="error"))

    async def op():
        raise GRL("slow down")

    with pytest.raises(GRL):
        await rl.with_rate_limit_retry(op, op_name="x", max_attempts=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_budget_preserves_rate_limit_error(monkeypatch, exc):
    monkeypatch.setattr(rl, "logger", Hostile(exc, only="error"))

    async def op():
        raise GRL("Please try again in 3600s.")

    with pytest.raises(GRL):
        await rl.with_rate_limit_retry(
            op, op_name="x", max_attempts=5, max_total_sleep=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_sleeping_warning_cannot_kill_retry(monkeypatch, exc):
    monkeypatch.setattr(rl, "logger", Hostile(exc, only="warning"))
    calls = {"n": 0}

    async def op():
        calls["n"] += 1
        if calls["n"] == 1:
            raise GRL("slow down")
        return "ok"

    out = await rl.with_rate_limit_retry(
        op, op_name="x", max_attempts=3, base_sleep=0.01,
        max_sleep=0.02, max_total_sleep=5.0)
    assert out == "ok" and calls["n"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_callback_error_log_cannot_kill_retry(monkeypatch, exc):
    monkeypatch.setattr(rl, "logger", Hostile(exc, only="error"))
    calls = {"n": 0}

    async def op():
        calls["n"] += 1
        if calls["n"] == 1:
            raise GRL("slow down")
        return "ok"

    def bad_callback(sleep_s, attempt):
        raise RuntimeError("callback down")

    out = await rl.with_rate_limit_retry(
        op, op_name="x", max_attempts=3, base_sleep=0.01,
        max_sleep=0.02, max_total_sleep=5.0, on_rate_limit=bad_callback)
    assert out == "ok" and calls["n"] == 2


@pytest.mark.asyncio
async def test_honest_logger_still_called(monkeypatch):
    honest = Hostile(RuntimeError, only="__never__")
    monkeypatch.setattr(rl, "logger", honest)
    calls = {"n": 0}

    async def op():
        calls["n"] += 1
        if calls["n"] == 1:
            raise GRL("slow down")
        return "ok"

    out = await rl.with_rate_limit_retry(
        op, op_name="x", max_attempts=3, base_sleep=0.01,
        max_sleep=0.02, max_total_sleep=5.0)
    assert out == "ok"
    assert honest.calls == ["warning"]


def test_no_raw_logger_calls():
    tree = ast.parse(Path(rl.__file__).read_text())
    raw = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logger"
        and node.func.attr in {"debug", "info", "warning", "error",
                               "exception", "critical"}
    ]
    # The only raw call allowed is inside _emit_log's getattr dispatch,
    # which is not a logger.<level> attribute call at all.
    assert raw == []
