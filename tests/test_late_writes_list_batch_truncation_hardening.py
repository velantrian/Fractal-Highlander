"""Diagnostics must not silently truncate at the first batch.

list_unsettled_writes used one LIMIT 1000 query per section, so every
blocker behind the first 1000 rows was invisible to settlement
diagnostics — an operator could settle everything listed and still
leave a group paused by a row never shown. The list now walks batches
with seen-key exclusion, bounded per section, same return shape.
Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw

BATCH = lw._CONTAIN_BATCH


def _row(kind, i):
    return {"kind": kind, "key": f"k{i}", "group_id": "personal",
            "state": "OPEN", "episode_uuid": None, "attempted_at": None,
            "events": ["ev1"]}


class _Db:
    """Simulated durable records honouring the seen-key exclusion."""

    def __init__(self, ingest=(), chat=()):
        self.ingest = list(ingest)
        self.chat = list(chat)
        self.queries = 0

    async def execute_query(self, cypher, **params):
        self.queries += 1
        seen = set(params.get("seen") or [])
        if "FractalIngestClaim" in cypher:
            return NS(records=[r for r in self.ingest
                               if r["key"] not in seen][:BATCH])
        return NS(records=[r for r in self.chat
                           if r["key"] not in seen][:BATCH])


@pytest.mark.asyncio
async def test_rows_behind_first_batch_are_listed():
    db = _Db(ingest=[_row("ingest", i) for i in range(BATCH + 1)],
             chat=[_row("chat", 10_000 + i) for i in range(BATCH + 2)])
    out = await lw.list_unsettled_writes(NS(driver=db))
    assert len(out) == 2 * BATCH + 3
    keys = {r["key"] for r in out}
    assert f"k{BATCH}" in keys and f"k{10_000 + BATCH + 1}" in keys


@pytest.mark.asyncio
async def test_small_list_stays_one_query_per_section():
    db = _Db(ingest=[_row("ingest", 1)], chat=[_row("chat", 2)])
    out = await lw.list_unsettled_writes(NS(driver=db))
    assert [r["key"] for r in out] == ["k1", "k2"]
    assert db.queries == 2


@pytest.mark.asyncio
async def test_duplicate_key_listed_once():
    row = _row("ingest", 1)
    db = _Db(ingest=[row, dict(row)])
    out = await lw.list_unsettled_writes(NS(driver=db))
    assert [r["key"] for r in out] == ["k1"]


@pytest.mark.asyncio
async def test_non_string_key_batch_terminates_and_fails_loud():
    # Exclusion cannot skip non-string keys; the walk must stop instead
    # of spinning, and validation must still refuse the dirty row.
    db = _Db(ingest=[dict(_row("ingest", i), key=i) for i in range(BATCH)])
    with pytest.raises(ValueError):
        await lw.list_unsettled_writes(NS(driver=db))
    assert db.queries <= 3


@pytest.mark.asyncio
async def test_walk_is_bounded_when_batches_never_exhaust():
    class Endless(_Db):
        async def execute_query(self, cypher, **params):
            if "FractalIngestClaim" in cypher:
                self.queries += 1
                base = len(params.get("seen") or [])
                return NS(records=[_row("ingest", base + i)
                                   for i in range(BATCH)])
            return await super().execute_query(cypher, **params)

    db = Endless()
    out = await lw.list_unsettled_writes(NS(driver=db))
    assert len(out) == lw._MAX_ROWS
    # _MAX_ROWS examined in BATCH-sized ingest queries + one chat query.
    assert db.queries == lw._MAX_ROWS // BATCH + 1
