"""core/late_writes hostile-logger must never break containment.

Probed 2026-12-17 (HOLES=17/17): this module logged through a local
``log`` and inline ``logging.getLogger(__name__)`` calls, invisible to
the ``logger.`` sweep that closed every other module. A hostile/broken
logger raising BaseException escaped verbatim with its message --
breaking the "Never raises" promise of finish_chat_attempts and
aborting containment sweeps mid-way. All 11 sites now go through
_safe_log, mirroring core.embeddings/api.jobs/simple_chat_agent. Sync
call, no await point: no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest

import core.late_writes as lw

SECRET = "late-writes-logger-secret"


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


@pytest.fixture
def hostile(monkeypatch):
    def install(exc):
        h = Hostile(exc)
        monkeypatch.setattr(lw, "logger", h)
        return h
    return install


@pytest.fixture(autouse=True)
def quiet_reopen(monkeypatch):
    async def fake_reopen(graphiti):
        return None
    monkeypatch.setattr(lw, "reopen_for_unsettled_writes", fake_reopen)


@pytest.mark.parametrize("exc", EXCS)
def test_finish_non_list_never_raises(hostile, exc):
    hostile(exc)
    asyncio.run(lw.finish_chat_attempts(None, "garbage", completed=True))


@pytest.mark.parametrize("exc", EXCS)
def test_finish_capped_never_raises(hostile, exc):
    hostile(exc)
    asyncio.run(lw.finish_chat_attempts(None, [{}] * 1001, completed=True))


@pytest.mark.parametrize("exc", EXCS)
def test_finish_malformed_never_raises(hostile, exc):
    hostile(exc)
    asyncio.run(lw.finish_chat_attempts(
        None, [{"id": 1, "group": "g", "uuid": "u", "revision": 0}],
        completed=True))


@pytest.mark.parametrize("exc", EXCS)
def test_finish_reopen_failure_never_raises(hostile, exc, monkeypatch):
    hostile(exc)

    async def bad_reopen(graphiti):
        raise RuntimeError("driver down")
    monkeypatch.setattr(lw, "reopen_for_unsettled_writes", bad_reopen)
    asyncio.run(lw.finish_chat_attempts(None, [{}], completed=False))


def test_honest_logger_still_receives(hostile):
    calls = []

    class Honest:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append(name)
    lw_logger = lw.logger
    try:
        lw.logger = Honest()
        asyncio.run(lw.finish_chat_attempts(None, "garbage", completed=True))
    finally:
        lw.logger = lw_logger
    assert calls == ["error"]


def test_no_raw_logger_sites():
    src = Path(lw.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    raw = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in ("debug", "info", "warning", "error",
                                  "exception", "critical"):
            continue
        recv = node.func.value
        # _safe_log's own getattr(logger, level)(...) is the one allowed site
        if isinstance(recv, ast.Name) and recv.id in ("log", "logger"):
            raw.append(node.lineno)
        if isinstance(recv, ast.Call):  # logging.getLogger(__name__).error(...)
            raw.append(node.lineno)
    assert raw == [], f"raw logger sites at lines {raw}"
