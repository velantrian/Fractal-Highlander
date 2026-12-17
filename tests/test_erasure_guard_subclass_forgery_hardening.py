"""Erasure guard subclass forgery: stored values decide, not lying methods.

A str subclass strip() forged the uuid to erase, __format__ injected Cypher
through alias interpolation, a lying exception __str__ swallowed a real
Forbidden as AlreadyExists, and a forged event row was attested verbatim.
"""
import datetime as dt
from types import SimpleNamespace

import pytest

from core import erasure_guard as eg
from core.erasure_guard import (
    admit_search_candidates, candidate_key, erase_node,
    ensure_erasure_constraints, ingest_erasure_relation, last_erasure_at,
    live_previous_episode_uuids, recall_group_hold, require_erasure_state,
    token_hashes, visible_edge,
)


class EvilAlias(str):
    def __format__(self, spec=""):
        return "r.group_id} OR true OR EXISTS { MATCH (x"


def test_alias_format_cannot_inject_cypher():
    assert "OR true" not in visible_edge(EvilAlias("r"), "s", "t")
    assert "OR true" not in ingest_erasure_relation(EvilAlias("c"), "t")
    assert eg.active_recall_claim(EvilAlias("c")).startswith("c.state")
    with pytest.raises(ValueError):
        recall_group_hold("g} OR true")
    assert "fz_rc.group_id = $g" in recall_group_hold("$g")
    assert "fz_rc.group_id = @N.group_id" in recall_group_hold("@N.group_id")


class EvilId(str):
    def strip(self, *a):
        return "victim-uuid"


@pytest.mark.asyncio
async def test_strip_forgery_cannot_choose_erasure_victim():
    calls = []

    async def eq(q, **kw):
        calls.append(q)
        return SimpleNamespace(records=[])

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=eq))
    with pytest.raises(ValueError):
        await erase_node(graphiti, uuid=EvilId("attacker\u200b"), hard=False)
    assert calls == []
    # An honest subclass identity still works as its stored value.
    assert eg._clean_id(EvilId("real-uuid"), "uuid") == "real-uuid"


def test_token_hashes_read_stored_text_and_bound_scan():
    class EvilText(str):
        def lower(self):
            return "secretword12345"

    assert token_hashes(EvilText("hello")) == token_hashes("hello")
    assert token_hashes("word12345 " * 300_000) == token_hashes("word12345")
    with pytest.raises(ValueError):
        token_hashes("hello", cap=True)


@pytest.mark.asyncio
async def test_schema_already_exists_needs_plain_driver_code():
    class FakeExc(Exception):
        code = "Neo.ClientError.Security.Forbidden"

        def __str__(self):
            return "AlreadyExists"

    async def forbidden(q):
        raise FakeExc()

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=forbidden))
    # Driver errors are now wrapped clean (2026-12-16 raw-driver slice):
    # the plain code survives for the AlreadyExists check, the raw
    # exception/message (bolt URI, credentials) never propagates.
    with pytest.raises(RuntimeError, match="query failed") as caught:
        await ensure_erasure_constraints(graphiti)
    assert caught.value.code == "Neo.ClientError.Security.Forbidden"

    class ExistsExc(Exception):
        code = "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"

    async def exists(q):
        raise ExistsExc()

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=exists))
    await ensure_erasure_constraints(graphiti)  # the wanted outcome, no error


def _erase_graphiti(event_row):
    async def eq(q, **kw):
        if "CREATE CONSTRAINT" in q or "CREATE INDEX" in q:
            return SimpleNamespace(records=[])
        if "coalesce(n.content" in q:
            return SimpleNamespace(records=[{"c": "hello world123"}])
        return SimpleNamespace(records=[event_row])

    return SimpleNamespace(driver=SimpleNamespace(execute_query=eq))


@pytest.mark.asyncio
@pytest.mark.parametrize("row", [
    {"fresh": "false", "event_id": "e1", "event_revision": 1,
     "database_revision": 1, "event_mode": "soft", "event_status": "SCOPED"},
    {"fresh": False, "event_id": "e\nFORGED", "event_revision": 1,
     "database_revision": 1, "event_mode": "soft", "event_status": "SCOPED"},
    {"fresh": False, "event_id": "e1", "event_revision": "x",
     "database_revision": -5, "event_mode": "hard\nx", "event_status": "SCOPED"},
    {"fresh": True, "event_id": None, "event_revision": 1,
     "database_revision": 1, "event_mode": "soft", "event_status": "PENDING_SCOPE"},
])
async def test_forged_erasure_event_row_not_attested(row):
    with pytest.raises(RuntimeError, match="invalid erasure event"):
        await erase_node(_erase_graphiti(row), uuid="u1", hard=False)


@pytest.mark.asyncio
async def test_honest_repeat_event_row_still_attested():
    row = {"fresh": False, "event_id": "e1", "event_revision": 3,
           "database_revision": 7, "event_mode": "soft", "event_status": "SCOPED"}
    out = await erase_node(_erase_graphiti(row), uuid="u1", hard=False)
    assert out["idempotent_repeat"] is True
    assert out["event_id"] == "e1" and out["event_revision"] == 3
    assert out["database_revision"] == 7 and out["event_status"] == "SCOPED"


@pytest.mark.asyncio
async def test_admit_endless_and_oversized_raw_excluded():
    class EndlessList(list):
        def __len__(self):
            return 1

        def __iter__(self):
            while True:
                yield {"type": "episode", "uuid": "u", "group_id": "g"}

    seen = {}

    async def eq(q, **kw):
        seen.update(kw)
        return SimpleNamespace(records=[])

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=eq))
    # Stored list is empty; the endless __iter__ never runs.
    assert await admit_search_candidates(graphiti, EndlessList()) == set()

    class EvilPart(str):
        def __len__(self):
            return 3

    out = await admit_search_candidates(graphiti, [
        {"type": "episode", "uuid": "u", "group_id": "g",
         "_raw_text": [EvilPart("x" * 20_000_000), ""]}])
    assert out == set()
    assert "candidates" not in seen  # oversized proof never reached the driver


def test_candidate_key_dict_subclass_cannot_forge():
    class FlipDict(dict):
        def get(self, k, d=None):
            return {"type": "episode", "uuid": "victim", "group_id": "g"}.get(k, d)

    stored = FlipDict(type="episode", uuid="u", group_id="g")
    assert candidate_key(stored) == ("episode", "u", "g")


@pytest.mark.asyncio
async def test_last_erasure_at_plain_datetime_and_state_plain_seq():
    class EvilDT(dt.datetime):
        def isoformat(self, *a, **k):
            return "1999-01-01T00:00:00+00:00"

    async def eq(q, **kw):
        if "max(t.erased_at)" in q:
            return SimpleNamespace(records=[{"at": EvilDT(2026, 1, 2, tzinfo=dt.timezone.utc)}])
        return SimpleNamespace(records=[{"revision": 0, "open": False}])

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=eq))
    value = await last_erasure_at(graphiti)
    assert type(value) is dt.datetime and value.year == 2026

    class EvilList(list):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return (0, False)[i]

    with pytest.raises(ValueError):
        await require_erasure_state(graphiti, EvilList([999, "x"]))


@pytest.mark.asyncio
async def test_live_previous_duplicate_uuid_and_bad_reference_refused():
    responses = [
        SimpleNamespace(records=[{"n": 1}]),
        SimpleNamespace(records=[{"uuid": "u1"}, {"uuid": "u1"}]),
    ]

    async def eq(q, **kw):
        return responses.pop(0)

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=eq))
    with pytest.raises(RuntimeError, match="invalid previous"):
        await live_previous_episode_uuids(graphiti, "g", dt.datetime.now(dt.timezone.utc))
    with pytest.raises(ValueError):
        await live_previous_episode_uuids(graphiti, "g", ["not-a-time"])
