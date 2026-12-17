"""knowledge/ingest hostile-logger must never mask ingest outcomes.

Probed 2026-12-17 (HOLES=9/9): raw logger calls in knowledge/ingest.py
let a hostile/broken logger raising BaseException escape verbatim with
its message -- breaking the "never raises" settlement/containment
contract, aborting a failed chunk before erasure containment and
unconfirmed-write counting, and losing the result of an ingest whose
chunks were already written and finalized. All 9 sites now go through
_safe_log, mirroring core.memory_ops/api.jobs. Sync call, no await
point: no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from tests.helpers.fence import mock_ingest_revision  # noqa: F401

from knowledge import ingest

SECRET = "bolt://neo4j:SECRET@host"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    """Raise exc(SECRET) only on selected levels; record the rest."""

    def __init__(self, exc, *levels):
        self.exc = exc
        self.levels = set(levels)
        self.calls = []

    def __getattr__(self, name):
        def fn(*a, **k):
            self.calls.append(name)
            if name in self.levels:
                raise self.exc(SECRET)
        return fn


def _graphiti(add_side=None):
    g = Mock()
    ep = Mock()
    ep.uuid = "ep-1"
    ep.episode.uuid = "ep-1"
    ep.extracted_entities = []
    ep.extracted_edges = []
    g.add_episode = AsyncMock(return_value=ep, side_effect=add_side)
    g.driver = Mock()
    g.driver.execute_query = AsyncMock(return_value=Mock(records=[]))
    return g


@pytest.fixture
def claims(monkeypatch):
    monkeypatch.setattr(ingest, "acquire_ingest_claim",
                        AsyncMock(return_value="tok-1"))
    monkeypatch.setattr(ingest, "mark_ingest_claim_write_attempt",
                        AsyncMock(return_value=1))
    monkeypatch.setattr(ingest, "mark_ingest_claim_episode_created",
                        AsyncMock())
    monkeypatch.setattr(ingest, "mark_ingest_claim_failed", AsyncMock())
    monkeypatch.setattr(ingest, "release_ingest_claim",
                        AsyncMock(return_value=True))
    monkeypatch.setattr(ingest, "finalize_episode_identity", AsyncMock())
    monkeypatch.setattr(ingest, "get_embedding", AsyncMock(return_value=None))


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_bounded_settlement_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "error"))

    async def failing():
        raise RuntimeError("settlement failed")

    async def self_cancel():
        raise asyncio.CancelledError()

    assert await ingest._bounded_settlement(failing(), what="x") is None
    assert await ingest._bounded_settlement(self_cancel(), what="x") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_find_similar_survives_hostile_logger(monkeypatch, exc):
    g = _graphiti()
    g.driver.execute_query = AsyncMock(side_effect=RuntimeError("down"))
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "debug"))
    assert await ingest.find_similar_episode(g, [0.1, 0.2]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_settle_unfinished_never_raises(monkeypatch, exc):
    monkeypatch.setattr(ingest, "release_ingest_claim",
                        AsyncMock(side_effect=RuntimeError("db down")))
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "error"))
    got = await ingest._settle_unfinished_claim(
        _graphiti(), group_id="grp", fingerprint="fp", token="t",
        write_started=False, error_type="RuntimeError")
    assert got == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_containment_never_raises(monkeypatch, exc):
    monkeypatch.setattr("core.late_writes.reopen_for_unsettled_writes",
                        AsyncMock(side_effect=RuntimeError("db down")))
    monkeypatch.setattr("core.erasure_guard.quarantine_unconfirmed_episode",
                        AsyncMock(side_effect=RuntimeError("db down")))
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "error"))
    await ingest._contain_if_erased_meanwhile(
        _graphiti(), "grp", 0, [], claim_fingerprint="fp")
    await ingest._contain_stale_derivation(_graphiti(), "ep-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_embedding_warning_survives_hostile_logger(
        monkeypatch, claims, exc):
    monkeypatch.setattr(ingest, "get_embedding",
                        AsyncMock(side_effect=RuntimeError("embed down")))
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "warning"))
    r = await ingest.ingest_text_document(_graphiti(), "hello world text")
    assert r["status"] == "ok" and r["added"] == 1
    assert any("embedding unavailable" in w for w in r["warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_chunk_failure_survives_hostile_logger(
        monkeypatch, claims, exc):
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "error"))
    r = await ingest.ingest_text_document(
        _graphiti(add_side=RuntimeError("graphiti down")),
        "hello world text")
    assert r["added"] == 0
    assert any("unconfirmed" in w for w in r["warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_final_info_survives_hostile_logger(monkeypatch, claims, exc):
    monkeypatch.setattr(ingest, "logger", Hostile(exc, "info"))
    r = await ingest.ingest_text_document(_graphiti(), "hello world text")
    assert r["status"] == "ok" and r["added"] == 1


@pytest.mark.asyncio
async def test_honest_logger_still_called(monkeypatch, claims):
    honest = Hostile(RuntimeError)  # no hostile levels
    monkeypatch.setattr(ingest, "logger", honest)
    r = await ingest.ingest_text_document(_graphiti(), "hello world text")
    assert r["added"] == 1
    assert "info" in honest.calls


def test_no_raw_logger_sites():
    src = Path(ingest.__file__).read_text()
    tree = ast.parse(src)
    raw = [n for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name)
           and n.func.value.id == "logger"]
    assert raw == []
