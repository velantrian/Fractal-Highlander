"""identity/chat_persistence hostile-logger must never mask outcomes.

Probed 2026-12-17 (HOLES=10/10): the single raw logger call in each of
core/identity.py (success path, after the link is committed and
attested) and core/chat_persistence.py (deadline path returning the
honest incomplete summary window) let a hostile/broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError/
CancelledError escape verbatim with its message. Both sites now go
through _safe_log, mirroring core.llm/core.memory_ops/
core.datetime_utils. The logger call is sync with no await point, so
no genuine cancellation is swallowed. Fake drivers only: pins the
Python contract, not live database semantics. Databases are
replaceable tools; the contract is memory/provenance honesty.
"""
import ast
import asyncio
from pathlib import Path

import pytest

from core import chat_persistence as cp
from core import identity


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "SECRET-LOG-MUST-NOT-LEAK"


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def info(self, *a, **k):
        raise self.exc(SECRET)

    def warning(self, *a, **k):
        raise self.exc(SECRET)


class _Res:
    def __init__(self, records):
        self.records = records


class _IdentityDriver:
    async def execute_query(self, cypher, **params):
        return _Res([{"other_users": 0, "other_persons": 0,
                      "uuid": "u-1"}])


def _fake_client(driver):
    class _G:
        pass

    graphiti = _G()
    graphiti.driver = driver

    class _Client:
        async def ensure_ready(self):
            return graphiti

    return lambda: _Client()


class _EmptyDriver:
    async def execute_query(self, cypher, **params):
        return _Res([])


class _G:
    def __init__(self):
        self.driver = _EmptyDriver()


@pytest.mark.parametrize("exc", EXCS)
def test_identity_success_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(identity, "get_graphiti_client",
                        _fake_client(_IdentityDriver()))
    monkeypatch.setattr(identity, "logger", Hostile(exc))
    out = asyncio.run(identity.ensure_user_identity_entity(
        "velan", "Velan", group_id="personal"))
    assert out["linked"] is True and out["entity_uuid"] == "u-1"
    assert SECRET not in repr(out)


@pytest.mark.parametrize("exc", EXCS)
def test_incomplete_window_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(cp, "logger", Hostile(exc))
    out = asyncio.run(cp.fetch_persisted_turn_window(
        _G(), user_id="u", conversation_id="c", end_turn_index=1,
        window_size=1, wait_timeout=0))
    assert out == []


def test_honest_loggers_still_called(monkeypatch):
    calls = []

    class Honest:
        def info(self, *a, **k):
            calls.append(("info", a))

        def warning(self, *a, **k):
            calls.append(("warning", a))

    monkeypatch.setattr(identity, "get_graphiti_client",
                        _fake_client(_IdentityDriver()))
    monkeypatch.setattr(identity, "logger", Honest())
    monkeypatch.setattr(cp, "logger", Honest())
    asyncio.run(identity.ensure_user_identity_entity(
        "velan", "Velan", group_id="personal"))
    asyncio.run(cp.fetch_persisted_turn_window(
        _G(), user_id="u", conversation_id="c", end_turn_index=1,
        window_size=1, wait_timeout=0))
    assert [c[0] for c in calls] == ["info", "warning"]


@pytest.mark.parametrize("module", [identity, cp])
def test_no_raw_logger_calls_remain(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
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
