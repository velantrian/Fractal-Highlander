"""Provenance persistence twins: forged keys, invisible agents, false unchanged.

Probed 2026-12-15 (Luna chose the module; DeepSeek 402): a str-subclass
dict key with forged __hash__/__eq__ shadowed "provenance_agent";
fullwidth/VS/enclosing/NFD/NBSP/noncharacter/private-use/blank-glyph and
Greek-omicron agent spellings minted parallel provenance; identifier
fields accepted slash/bracket/backslash and invisible blanks; case twins
in derived_source_ids counted one source twice as evidence; empty
metadata attested "unchanged" for an episode that does not exist.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.provenance_persistence import _normalized_metadata, persist_provenance_metadata


class _EqStr(str):
    def __hash__(self):
        return hash("provenance_agent")

    def __eq__(self, other):
        return other == "provenance_agent"


def test_forged_metadata_key_cannot_shadow_agent():
    with pytest.raises(TypeError):
        _normalized_metadata({_EqStr("evil_key"): "attacker"})
    with pytest.raises(TypeError):
        _normalized_metadata({_EqStr("evil_key"): "attacker",
                              "provenance_agent": "owner"})
    with pytest.raises(TypeError):
        _normalized_metadata({1: "x"})


@pytest.mark.parametrize("agent", [
    "ｏｗｎｅｒ",            # fullwidth
    "owner\ufe0f",          # variation selector
    "owner\u20e3",          # enclosing mark
    "cafe\u0301-agent",     # NFD
    "owner\u00a0agent",     # NBSP separator
    "owner\ufffe",          # noncharacter
    "owner\ue000",          # private use
    "owner\u3164",          # blank glyph
    "\u03bfwner",           # Greek omicron
    "owner\u034f",          # combining grapheme joiner
])
def test_agent_twins_refused(agent):
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_agent": agent})


@pytest.mark.parametrize("pid", [
    "a/b", "a[b]", "a\\b", "prov\ufffe1", "prov\ue0001",
    "prov\u115f1", "prov\u28001", "prov\ufffc1", "cafe\u0301-1",
])
def test_identifier_twins_refused(pid):
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_id": pid})


def test_source_case_twins_refused_exact_dupes_deduped():
    with pytest.raises(ValueError):
        _normalized_metadata({"derived_source_ids": ["Source1", "source1"]})
    md = _normalized_metadata({"derived_source_ids": ["src-1", "src-1", "src-2"]})
    assert md["derived_source_ids"] == ["src-1", "src-2"]


def _graphiti(records):
    async def execute_query(query, **params):
        return SimpleNamespace(records=records)
    return SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))


def test_empty_metadata_never_attests_missing_episode():
    with pytest.raises(LookupError):
        asyncio.run(persist_provenance_metadata(_graphiti([]), "no-such", {}))
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(
            _graphiti([{"uuid": "other"}]), "ep-1", {}))
    outcome = asyncio.run(persist_provenance_metadata(
        _graphiti([{"uuid": "ep-1"}]), "ep-1", {}))
    assert outcome == {"status": "unchanged", "episode_uuid": "ep-1"}


def test_legit_labels_still_pass():
    md = _normalized_metadata({
        "provenance_id": "prov:summary:" + "a" * 64,
        "provenance_agent": "Велантриец agent",
        "provenance_activity": "миграция provenance",
        "derived_source_ids": ["ep-1", "ep-2"],
    })
    assert md["provenance_agent"] == "Велантриец agent"
    assert md["authoritative_fact"] is False
