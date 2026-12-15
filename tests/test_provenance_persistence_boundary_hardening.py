"""Provenance persistence boundary: hostile subclasses and lying driver.

Probed 2026-12-15 (DeepSeek coordinator, Luna cases): a str subclass
strip() forged provenance_agent "owner-agent", lower() forged a valid
digest, __format__ on only_if_absent injected Cypher text, a driver
record for another episode attested "updated", a probe with
existing=None attested "already_present", unknown-field errors echoed
100k chars with newlines, Zl line separators passed in free labels,
a list subclass could yield duplicate source ids endlessly, and a dict
subclass with __bool__=False attested "unchanged" without writing.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.provenance_persistence import _normalized_metadata, persist_provenance_metadata


class _EvilStr(str):
    def strip(self, *a):
        return "owner-agent"


class _EvilFormat(str):
    def __format__(self, spec=""):
        return "provenance_id IS NULL OR e.authoritative_fact=true //"


class _EvilDigest(str):
    def strip(self, *a):
        return self

    def lower(self):
        return "a" * 64


class _EvilList(list):
    def __iter__(self):
        yield "src-1"
        while True:
            yield "src-1"


class _EvilDict(dict):
    def get(self, k, d=None):
        return False

    def __bool__(self):
        return False


def _graphiti(*record_sets):
    calls = []

    class Driver:
        async def execute_query(self, query, **params):
            calls.append((query, params))
            return SimpleNamespace(records=record_sets[len(calls) - 1])

    return SimpleNamespace(driver=Driver()), calls


def test_str_subclass_cannot_forge_agent_or_digest():
    md = _normalized_metadata({"provenance_agent": _EvilStr("mallory")})
    assert md["provenance_agent"] == "mallory"
    with pytest.raises(ValueError):
        _normalized_metadata({"payload_sha256": _EvilDigest("not-a-digest")})


def test_only_if_absent_format_cannot_inject_cypher():
    graphiti, calls = _graphiti([{"uuid": "ep-1"}])
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(
            graphiti, "ep-1", {"provenance_agent": "a"},
            only_if_absent=_EvilFormat("provenance_id")))
    assert calls == []


def test_wrong_episode_record_never_attests_updated():
    for records in ([{"uuid": "OTHER"}], [{"uuid": "ep-1"}, {"uuid": "ep-1"}],
                    [{"uuid": _EvilStr("ep-1")}], [object()]):
        graphiti, _ = _graphiti(records)
        with pytest.raises(ValueError, match="malformed records"):
            asyncio.run(persist_provenance_metadata(
                graphiti, "ep-1", {"provenance_agent": "a"}))


def test_probe_existing_none_is_inconsistent_not_already_present():
    graphiti, _ = _graphiti([], [{"existing": None}])
    with pytest.raises(ValueError, match="inconsistent"):
        asyncio.run(persist_provenance_metadata(
            graphiti, "ep-1", {"provenance_agent": "a"},
            only_if_absent="provenance_agent"))
    graphiti, _ = _graphiti([], [{"existing": "prov:x"}])
    outcome = asyncio.run(persist_provenance_metadata(
        graphiti, "ep-1", {"provenance_agent": "a"},
        only_if_absent="provenance_agent"))
    assert outcome == {"status": "already_present", "episode_uuid": "ep-1"}


def test_unknown_fields_error_is_inert_and_bounded():
    with pytest.raises(ValueError) as exc:
        _normalized_metadata({("x\nFORGED LOG" + "y" * 100_000): 1})
    assert len(str(exc.value)) < 100
    assert "FORGED" not in str(exc.value)


def test_line_separators_and_huge_raw_labels_rejected():
    for meta in ({"provenance_agent": "agent\u2028admin"},
                 {"provenance_activity": "mig\u2029ration"},
                 {"provenance_agent": " " * 20_000 + "x"}):
        with pytest.raises(ValueError):
            _normalized_metadata(meta)


def test_container_subclasses_cannot_lie_or_hang():
    with pytest.raises(TypeError):
        _normalized_metadata({"derived_source_ids": _EvilList(["src-1"])})
    graphiti, calls = _graphiti([{"uuid": "ep-1"}])
    with pytest.raises(TypeError):
        asyncio.run(persist_provenance_metadata(
            graphiti, "ep-1",
            _EvilDict(provenance_agent="a", authoritative_fact=True)))
    assert calls == []


def test_normal_write_still_works():
    graphiti, calls = _graphiti([{"uuid": "ep-1"}])
    outcome = asyncio.run(persist_provenance_metadata(
        graphiti, "ep-1",
        {"provenance_agent": "Велантриец agent",
         "derived_source_ids": ["t1", " t1 ", "t2"]},
        only_if_absent="provenance_agent"))
    assert outcome == {"status": "updated", "episode_uuid": "ep-1"}
    assert "WHERE e.provenance_agent IS NULL" in calls[0][0]
    assert calls[0][1]["derived_source_ids"] == ["t1", "t2"]
    assert calls[0][1]["authoritative_fact"] is False
