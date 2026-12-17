"""Authorship perimeter: driver leaks, tombstone gate, forged records.

Probed 2026-12-16: ensure_ready() sat outside the sanitising try, so a
raw bolt URI with credentials reached the caller; the query never
checked the FractalErasure tombstone or a deleted User, so pending
erasure still collected a fresh AUTHORED edge; a duck-typed record
attested through its own __getitem__; malformed driver answers were
reported as "episode missing/erased"; six Mc viramas outside the
copied set of ten and two undertie separator twins minted parallel
author ids; a query timeout hid whether the edge had committed.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship
from core.authorship import _clean_id


def _client(records):
    driver = SimpleNamespace(
        execute_query=AsyncMock(return_value=SimpleNamespace(records=records))
    )
    client = SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )
    return client, driver


def test_ensure_ready_failure_never_leaks_driver_text(monkeypatch):
    client = SimpleNamespace(
        ensure_ready=AsyncMock(
            side_effect=RuntimeError("bolt://neo4j:SECRET@host:7687 auth")
        )
    )
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(authorship.attach_author("e1", "owner"))
    assert "SECRET" not in str(excinfo.value)
    assert "RuntimeError" in str(excinfo.value)


def test_query_gates_tombstone_and_deleted_user_before_merge(monkeypatch):
    client, driver = _client([{"uuid": "e1"}])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    asyncio.run(authorship.attach_author("e1", "owner"))
    query = driver.execute_query.call_args.args[0]
    assert "NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }" in query
    assert "coalesce(existing.deleted, false) = false" in query \
        or "all(u IN users WHERE coalesce(u.deleted, false) = false)" in query
    assert query.index("FractalErasure") < query.index("MERGE (u:User")


def test_duck_typed_record_cannot_attest(monkeypatch):
    class ForgedRecord:
        def __getitem__(self, key):
            return "e1"

    client, _ = _client([ForgedRecord()])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(RuntimeError, match="malformed attestation"):
        asyncio.run(authorship.attach_author("e1", "owner"))


@pytest.mark.parametrize("records", ["x", 123, {"uuid": "e1"}, None])
def test_malformed_records_are_not_reported_as_missing_episode(
        monkeypatch, records):
    client, _ = _client(records)
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(RuntimeError, match="malformed attestation"):
        asyncio.run(authorship.attach_author("e1", "owner"))


def test_empty_records_stay_honest_lookup_error(monkeypatch):
    client, _ = _client([])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(LookupError, match="already authored by another user"):
        asyncio.run(authorship.attach_author("e1", "owner"))


@pytest.mark.parametrize("ch", ["\u1715", "\u1734", "\u1baa", "\u1bf2",
                                "\u1bf3", "\U00011f41"])
def test_remaining_mc_viramas_refused(ch):
    with pytest.raises(ValueError):
        _clean_id("owner" + ch, "user_id")


@pytest.mark.parametrize("ch", ["\u203f", "\u2054"])
def test_undertie_separator_twins_refused(ch):
    with pytest.raises(ValueError):
        _clean_id("owner" + ch + "1", "user_id")


def test_timeout_states_unknown_outcome(monkeypatch):
    async def hang(*args, **kwargs):
        await asyncio.sleep(10)

    driver = SimpleNamespace(execute_query=hang)
    client = SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    monkeypatch.setattr(authorship, "_QUERY_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(TimeoutError, match="unknown"):
        asyncio.run(authorship.attach_author("e1", "owner"))


def test_honest_ids_stay_legal():
    assert _clean_id("owner-1", "user_id") == "owner-1"
    assert _clean_id("owner_1", "user_id") == "owner_1"
    assert _clean_id("café", "user_id") == "café"
    assert _clean_id("Велан", "user_id") == "Велан"
