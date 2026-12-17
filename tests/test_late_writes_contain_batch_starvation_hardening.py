"""Contain sweep must walk past a full batch of dirty/failing rows.

contain_known_unsettled_writes used one LIMIT 1000 query per section.
Dirty or failing rows stay unsettled, so every later sweep returned the
same first batch and honest rows behind it were never contained — the
group stayed paused forever despite a known episode UUID. The sweep now
batches with seen-key exclusion, bounded per sweep. Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw

BATCH = lw._CONTAIN_BATCH


class _Db:
    """Simulated durable records: unsettled rows persist across sweeps."""

    def __init__(self, claims=(), chats=()):
        self.claims = list(claims)
        self.chats = list(chats)
        self.queries = 0

    async def execute_query(self, cypher, **params):
        self.queries += 1
        seen = set(params.get("seen") or [])
        if "SET c.late_settled_at" in cypher:
            return NS(records=[{"k": params["k"]}])
        if "SET a.state='SETTLED'" in cypher:
            return NS(records=[{"id": params["id"]}])
        if "RETURN c.claim_key" in cypher:
            return NS(records=[c for c in self.claims if c["k"] not in seen][:BATCH])
        if "RETURN a.attempt_id" in cypher:
            return NS(records=[a for a in self.chats if a["id"] not in seen][:BATCH])
        return NS(records=[])


def _dirty_claims(n=BATCH):
    return [{"k": f"k{i}", "g": "personal\u2800", "r": 1, "u": f"u{i}"}
            for i in range(n)]


def _dirty_chats(n=BATCH):
    return [{"id": f"a{i}", "g": "personal\u2800", "r": 1, "u": f"u{i}"}
            for i in range(n)]


@pytest.mark.asyncio
async def test_honest_rows_behind_full_dirty_batch_are_contained(monkeypatch):
    marked = []

    async def fake_mark(graphiti, group, revision, uuids, **kw):
        marked.append(uuids[0])

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    db = _Db(
        claims=_dirty_claims() + [
            {"k": "k-honest", "g": "personal", "r": 1, "u": "u-honest"}],
        chats=_dirty_chats() + [
            {"id": "a-honest", "g": "personal", "r": 1, "u": "u-honest2"}],
    )
    out = await lw.contain_known_unsettled_writes(NS(driver=db))
    assert out == {"contained": 2}
    assert marked == ["u-honest", "u-honest2"]


@pytest.mark.asyncio
async def test_honest_row_behind_full_failing_batch_is_contained(monkeypatch):
    async def fake_mark(graphiti, group, revision, uuids, **kw):
        if uuids[0] != "u-honest":
            raise RuntimeError("marking unavailable")

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    claims = [{"k": f"k{i}", "g": "personal", "r": 1, "u": f"u{i}"}
              for i in range(BATCH)]
    claims.append({"k": "k-honest", "g": "personal", "r": 1, "u": "u-honest"})
    out = await lw.contain_known_unsettled_writes(NS(driver=_Db(claims=claims)))
    assert out == {"contained": 1}


@pytest.mark.asyncio
async def test_non_string_key_batch_terminates_without_spinning(monkeypatch):
    async def fake_mark(graphiti, group, revision, uuids, **kw):
        raise AssertionError("non-string keys must never be processed")

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    claims = [{"k": i, "g": "personal", "r": 1, "u": f"u{i}"} for i in range(BATCH)]
    db = _Db(claims=claims)
    out = await lw.contain_known_unsettled_writes(NS(driver=db))
    assert out == {"contained": 0}
    # One claims batch (no new string key -> stop) + one empty chats batch.
    assert db.queries == 2


@pytest.mark.asyncio
async def test_sweep_is_bounded_when_batches_never_exhaust(monkeypatch):
    async def fake_mark(graphiti, group, revision, uuids, **kw):
        raise AssertionError("dirty rows must never be marked")

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)

    class Endless(_Db):
        async def execute_query(self, cypher, **params):
            if "RETURN c.claim_key" in cypher:
                self.queries += 1
                base = len(params.get("seen") or [])
                return NS(records=[
                    {"k": f"k{base + i}", "g": "personal\u2800", "r": 1,
                     "u": f"u{base + i}"} for i in range(BATCH)])
            return await super().execute_query(cypher, **params)

    db = Endless()
    out = await lw.contain_known_unsettled_writes(NS(driver=db))
    assert out == {"contained": 0}
    # _MAX_ROWS examined in BATCH-sized claims queries + one chats query.
    assert db.queries == lw._MAX_ROWS // BATCH + 1


@pytest.mark.asyncio
async def test_small_batch_stays_one_query_per_section(monkeypatch):
    marked = []

    async def fake_mark(graphiti, group, revision, uuids, **kw):
        marked.append(uuids[0])

    monkeypatch.setattr("core.erasure_scope.mark_late_write", fake_mark)
    claim = {"k": "k1", "g": "personal", "r": 1, "u": "u1"}
    db = _Db(claims=[claim, dict(claim)])  # duplicate row: one containment
    out = await lw.contain_known_unsettled_writes(NS(driver=db))
    assert out == {"contained": 1}
    assert marked == ["u1"]
    # claims batch + settlement update + chats batch; no second batch query.
    assert db.queries == 3
