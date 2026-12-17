"""Provenance persistence visible base: phantom labels, Mc-virama twins.

Probed 2026-12-15 (DeepSeek balance 402 per journal, local volume only):
punctuation-only labels ("...", "___", "---", "—") attested a phantom
provenance_id/agent/activity, derived source and episode uuid, although
chat_persistence._require_id already demands a visible base of the same
fields; Mc-class viramas (U+A9C0 Javanese pangkon and kin) rendered as
nothing yet minted an "agent" twin the Mn/Me refusal never sees; and
{"authoritative_fact": False} alone wrote SET authoritative_fact=false
and attested "updated" for an episode that gained no provenance at all.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.provenance_persistence import _normalized_metadata, persist_provenance_metadata

_MC_VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
               "\U0001134d", "\U000116b6", "\U0001193d"]
_PUNCT_ONLY = ["...", "___", "---", "—", "·", "''", "///", " : "]


@pytest.mark.parametrize("label", _PUNCT_ONLY)
@pytest.mark.parametrize("field", ["provenance_id", "provenance_activity",
                                   "provenance_agent"])
def test_punctuation_only_provenance_label_refused(field, label):
    with pytest.raises(ValueError):
        _normalized_metadata({field: label})


@pytest.mark.parametrize("label", _PUNCT_ONLY)
def test_punctuation_only_source_id_refused(label):
    with pytest.raises(ValueError):
        _normalized_metadata({"derived_source_ids": ["src-1", label]})


def test_punctuation_only_episode_uuid_refused():
    graphiti = SimpleNamespace(driver=SimpleNamespace(
        execute_query=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("driver must not be reached"))))
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(
            graphiti, "...", {"provenance_id": "p1"}))


@pytest.mark.parametrize("virama", _MC_VIRAMAS)
def test_mc_virama_twin_and_phantom_refused(virama):
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_agent": "agent" + virama})
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_agent": virama})
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_id": "prov" + virama})


def test_authoritative_fact_alone_is_not_provenance():
    with pytest.raises(ValueError):
        _normalized_metadata({"authoritative_fact": False})


def test_honest_labels_still_pass():
    out = _normalized_metadata({
        "provenance_id": "prov:summary:1",
        "provenance_activity": "chat_summary_synthesis",
        "provenance_agent": "fractal:summary",
        "derived_source_ids": ["src-1", "Велан"],
    })
    assert out["provenance_agent"] == "fractal:summary"
    assert out["authoritative_fact"] is False
    # Cyrillic, accented Latin, emoji symbol and Devanagari Mc vowel
    # signs are visible content, not phantom labels.
    for agent in ["Велан", "café", "🌿 agent", "किताब", "agent-1"]:
        assert _normalized_metadata(
            {"provenance_agent": agent})["provenance_agent"] == agent
    # authoritative_fact=False beside a real field stays legitimate.
    out = _normalized_metadata({"provenance_id": "p1",
                                "authoritative_fact": False})
    assert out["provenance_id"] == "p1"
