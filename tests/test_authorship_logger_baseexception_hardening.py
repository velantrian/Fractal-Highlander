"""Authorship success-path logger: BaseException mirror closed.

Probed 2026-12-17 (HOLES=5/5): attach_author commits and attests the
AUTHORED edge, then called logger.info unguarded. A hostile or broken
logger raising KeyboardInterrupt/SystemExit/custom
BaseException(secret) escaped verbatim, so the caller saw failure (and
a secret) though the edge had committed -- the same hostile-logger
class closed in task_registry drain. The honest logger must still be
called, and a genuine driver failure must still fail (the guard covers
only the post-commit log line, never the attestation).
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship

SECRET = "SECRET-LOG-VALUE"


class Boom(BaseException):
    pass


def _client(records):
    driver = SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=records)))
    return SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver)))


def _run(monkeypatch, logger, records=None):
    if records is None:
        records = [{"uuid": "e1"}]
    monkeypatch.setattr(authorship, "get_graphiti_client",
                        lambda: _client(records))
    monkeypatch.setattr(authorship, "logger", logger)
    return asyncio.run(authorship.attach_author("e1", "owner"))


@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET), Boom(SECRET),
                                 asyncio.CancelledError(SECRET),
                                 RuntimeError(SECRET)])
def test_hostile_logger_cannot_mask_committed_attach(monkeypatch, exc):
    class EvilLogger:
        def info(self, *args, **kwargs):
            raise exc

    # No exception, no secret: the attested success stands.
    assert _run(monkeypatch, EvilLogger()) is None


def test_honest_logger_still_called(monkeypatch):
    calls = []
    logger = SimpleNamespace(info=lambda *a, **k: calls.append((a, k)))
    assert _run(monkeypatch, logger) is None
    assert calls == [(("Attached author to episode %s", "e1"), {})]


def test_logger_guard_does_not_swallow_attestation_failure(monkeypatch):
    calls = []
    logger = SimpleNamespace(info=lambda *a, **k: calls.append((a, k)))
    with pytest.raises(LookupError):
        _run(monkeypatch, logger, records=[])
    assert calls == []
