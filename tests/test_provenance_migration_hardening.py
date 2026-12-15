"""Provenance migration/persist/authorship must not invent lineage."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship
from core.provenance_migration import apply_ready_plan, plan_legacy_artifact
from core.provenance_persistence import persist_provenance_metadata

DIGEST = "a" * 64


def _record(**overrides):
    record = {
        "uuid": "summary-1",
        "episode_kind": "chat_summary",
        "content": "summary",
        "summarized_turns": ["t1", "t2"],
        "provenance_id": None,
    }
    record.update(overrides)
    return record


def _graphiti(*record_sets):
    driver = SimpleNamespace(execute_query=AsyncMock(side_effect=[
        SimpleNamespace(records=list(records)) for records in record_sets
    ]))
    return SimpleNamespace(driver=driver), driver


def test_string_or_dict_sources_never_become_ready():
    for raw in ("episode-1", {"t1": 1}, 42, {"t1"}):
        plan = plan_legacy_artifact(_record(summarized_turns=raw))
        assert plan["status"] == "BLOCKED_INVALID_SOURCE_IDS", raw
        assert plan["writes_performed"] is False


def test_non_string_source_entries_are_not_coerced():
    plan = plan_legacy_artifact(_record(summarized_turns=["t1", None, 42]))
    assert plan["status"] == "BLOCKED_INVALID_SOURCE_IDS"


def test_sources_are_cleaned_and_deduped_first_wins():
    plan = plan_legacy_artifact(_record(summarized_turns=[" t2 ", "t1", "t2", ""]))
    assert plan["status"] == "READY"
    assert plan["source_ids"] == ["t2", "t1"]


def test_unreadable_existing_provenance_blocks_without_claiming_migrated():
    for existing in (123, "   ", ["prov:x"]):
        plan = plan_legacy_artifact(_record(provenance_id=existing))
        assert plan["status"] == "BLOCKED_INVALID_PROVENANCE", existing


def test_missing_uuid_and_non_string_content_block():
    assert plan_legacy_artifact(_record(uuid="  "))["status"] == "BLOCKED_MISSING_UUID"
    assert plan_legacy_artifact(_record(uuid=7))["status"] == "BLOCKED_MISSING_UUID"
    assert plan_legacy_artifact(_record(content=123))["status"] == "BLOCKED_INVALID_RECORD"
    with pytest.raises(TypeError):
        plan_legacy_artifact("not-a-record")


def test_forged_ready_plan_is_rejected_before_any_write():
    graphiti, driver = _graphiti([{"uuid": "victim"}])
    forged = {
        "status": "READY", "kind": "chat_summary", "uuid": "victim",
        "source_ids": ["t1"], "writes_performed": False,
        "provenance": {
            "provenance_id": "prov:chat_summary:forged",
            "activity": "chat_summary_synthesis", "agent": "fractal:summary",
            "payload_sha256": DIGEST, "source_ids": ["t1"],
            "authoritative_fact": False,
        },
    }
    with pytest.raises(ValueError, match="does not match its derivation"):
        asyncio.run(apply_ready_plan(graphiti, forged))
    driver.execute_query.assert_not_called()


def test_apply_writes_conditionally_and_reports_race_as_already_migrated():
    plan = plan_legacy_artifact(_record())
    graphiti, driver = _graphiti([{"uuid": "summary-1"}])
    applied = asyncio.run(apply_ready_plan(graphiti, plan))
    assert applied["status"] == "APPLIED" and applied["writes_performed"] is True
    query = driver.execute_query.call_args.args[0]
    assert "WHERE e.provenance_id IS NULL" in query

    # Provenance appeared between scan and apply: no overwrite, no fake APPLIED.
    graphiti, driver = _graphiti([], [{"existing": "prov:chat_summary:other"}])
    raced = asyncio.run(apply_ready_plan(graphiti, plan))
    assert raced["status"] == "ALREADY_MIGRATED"
    assert raced["writes_performed"] is False


def test_persist_validates_values_before_writing():
    graphiti, driver = _graphiti([{"uuid": "u"}])
    bad = [
        {"provenance_id": 123},
        {"derived_source_ids": "episode-1"},
        {"derived_source_ids": []},
        {"payload_sha256": "not-hex"},
        {"authoritative_fact": 0},
        {"provenance_agent": "evil\nagent"},
    ]
    for metadata in bad:
        with pytest.raises((TypeError, ValueError)):
            asyncio.run(persist_provenance_metadata(graphiti, "u", metadata))
    with pytest.raises(TypeError):
        asyncio.run(persist_provenance_metadata(graphiti, "u", "provenance_id"))
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(graphiti, "  ", {"provenance_id": "p"}))
    driver.execute_query.assert_not_called()


def test_persist_normalizes_and_dedupes_sources():
    graphiti, driver = _graphiti([{"uuid": "u"}])
    outcome = asyncio.run(persist_provenance_metadata(graphiti, " u ", {
        "provenance_id": " prov:x ", "payload_sha256": DIGEST.upper(),
        "derived_source_ids": [" t1 ", "t1", "t2"],
    }))
    assert outcome == {"status": "updated", "episode_uuid": "u"}
    params = driver.execute_query.call_args.kwargs
    assert params["derived_source_ids"] == ["t1", "t2"]
    assert params["payload_sha256"] == DIGEST
    assert params["authoritative_fact"] is False


def test_attach_author_matches_episode_before_merging_user(monkeypatch):
    driver = SimpleNamespace(
        execute_query=AsyncMock(return_value=SimpleNamespace(records=[{"uuid": "e1"}]))
    )
    client = SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    asyncio.run(authorship.attach_author(" e1 ", " owner "))
    query = driver.execute_query.call_args.args[0]
    assert query.index("MATCH (e:Episodic") < query.index("MERGE (u:User")
    assert "size(episodes) = 1" in query
    assert driver.execute_query.call_args.kwargs == {
        "user_id": "owner", "episode_uuid": "e1",
    }
    with pytest.raises(ValueError):
        asyncio.run(authorship.attach_author("e1", "  "))
    with pytest.raises(TypeError):
        asyncio.run(authorship.attach_author(None, "owner"))
