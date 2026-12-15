"""Invisible-identity hardening for provenance + dedupe (2026-12-15 pass).

Bidi/zero-width/surrogate/mixed-script identifiers used to mint look-alike
provenance, plan READY then crash at apply, or attest a false "updated"
from malformed driver records. Scans were bounded by unique count only,
so endless duplicates hung the caller.
"""

import asyncio
import itertools

import pytest

from core.provenance import build_provenance_record, provenance_id
from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)
from core.provenance_persistence import persist_provenance_metadata
from queries.dedupe_entities import fetch_entities, group_entities

BIDI = "\u202e"
ZWSP = "\u200b"
SURR = "\ud800"
CYR_A = "\u0430"  # Cyrillic а, renders as Latin a


def _record(**over):
    base = {"uuid": "u1", "episode_kind": "chat_summary",
            "content": "x", "summarized_turns": ["t1"]}
    base.update(over)
    return base


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.results.pop(0)


class _Graphiti:
    def __init__(self, results):
        self.driver = _Driver(results)


def test_bidi_or_zwsp_agent_and_source_refused():
    with pytest.raises(ValueError):
        build_provenance_record(kind="chat_summary", source_ids=["s1"],
                                activity="a", agent="fractal" + BIDI + "evil")
    with pytest.raises(ValueError):
        build_provenance_record(kind="chat_summary", source_ids=["s1" + ZWSP],
                                activity="a", agent="ag")
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["s1"], activity="a" + ZWSP)


def test_surrogate_source_is_clean_value_error_not_encode_crash():
    with pytest.raises(ValueError, match="control or format"):
        build_provenance_record(kind="chat_summary", source_ids=["s" + SURR],
                                activity="a", agent="ag")


def test_mixed_script_and_whitespace_source_refused():
    with pytest.raises(ValueError):
        build_provenance_record(kind="chat_summary", source_ids=["s" + CYR_A],
                                activity="a", agent="ag")
    with pytest.raises(ValueError):
        build_provenance_record(kind="chat_summary", source_ids=["s 1"],
                                activity="a", agent="ag")


def test_endless_duplicate_sources_fail_closed():
    with pytest.raises(ValueError, match="scanned"):
        provenance_id(kind="summary", source_ids=itertools.repeat("s1"),
                      activity="a")


def test_non_iterable_sources_clean_type_error():
    with pytest.raises(TypeError):
        provenance_id(kind="summary", source_ids=123, activity="a")


def test_plan_bidi_uuid_blocked_not_ready_then_crash():
    assert plan_legacy_artifact(_record(uuid="u1" + BIDI))["status"] == \
        "BLOCKED_INVALID_UUID"
    assert plan_legacy_artifact(_record(uuid=""))["status"] == \
        "BLOCKED_MISSING_UUID"


def test_plan_zwsp_source_and_bidi_existing_provenance_blocked():
    assert plan_legacy_artifact(
        _record(summarized_turns=["t1" + ZWSP]))["status"] == \
        "BLOCKED_INVALID_SOURCE_IDS"
    assert plan_legacy_artifact(
        _record(provenance_id="prov:x" + BIDI))["status"] == \
        "BLOCKED_INVALID_PROVENANCE"
    assert plan_legacy_artifact(_record())["status"] == "READY"


def test_scan_malformed_row_visible_not_fatal():
    graphiti = _Graphiti([_Result([123, _record()])])
    plans = asyncio.run(scan_legacy_derived(graphiti))
    assert [p["status"] for p in plans] == ["BLOCKED_INVALID_RECORD", "READY"]


def test_scan_malformed_records_refused():
    with pytest.raises(ValueError, match="malformed records"):
        asyncio.run(scan_legacy_derived(_Graphiti([_Result("abc")])))


def test_persist_string_records_never_attest_updated():
    with pytest.raises(ValueError, match="malformed records"):
        asyncio.run(persist_provenance_metadata(
            _Graphiti([_Result("yes")]), "u1", {"provenance_id": "p1"}))
    with pytest.raises(ValueError, match="malformed records"):
        asyncio.run(persist_provenance_metadata(
            _Graphiti([object()]), "u1", {"provenance_id": "p1"}))


def test_persist_unhashable_only_if_absent_clean_error():
    with pytest.raises(ValueError, match="provenance field"):
        asyncio.run(persist_provenance_metadata(
            _Graphiti([_Result([])]), "u1", {"provenance_id": "p1"},
            only_if_absent=["provenance_id"]))


def test_apply_unknown_outcome_not_claimed_applied(monkeypatch):
    import core.provenance_migration as migration

    async def fake_persist(*args, **kwargs):
        return {"status": "something_else"}

    monkeypatch.setattr(migration, "persist_provenance_metadata", fake_persist)
    plan = plan_legacy_artifact(_record())
    with pytest.raises(ValueError, match="unknown outcome"):
        asyncio.run(apply_ready_plan(_Graphiti([]), plan))


def test_dedupe_surrogate_and_mixed_script_identity_refused():
    entity = {"uuid": "u" + SURR, "name": "N", "normalized_name": "n",
              "group_id": "g1"}
    with pytest.raises(ValueError):
        group_entities([entity])
    entity = {"uuid": "u1", "name": "N", "normalized_name": "n",
              "group_id": "g" + CYR_A}
    with pytest.raises(ValueError):
        group_entities([entity])
    # A genuinely mixed-script human name is not an identifier: allowed.
    entity = {"uuid": "u1", "name": "Москва City",
              "normalized_name": "москва city", "group_id": "g1"}
    assert len(group_entities([entity])) == 1


def test_fetch_entities_malformed_records_refused():
    class Driver:
        async def execute_query(self, query, **kwargs):
            return _Result("not-a-list")

    with pytest.raises(ValueError, match="malformed records"):
        asyncio.run(fetch_entities(Driver()))
