"""Provenance persistence currency/math phantoms + musical-stem twins.

Probed 2026-12-16 (local only; DeepSeek peak window 02:00-05:00 Berlin
and balance 402 per journal, Nemotron untouched): _label counted every
S category as a visible base, so a bare "$"/"€"/"£" (Sc), "+"/"|"/"~"
(Sm) or "^"/"`" (Sk) attested a phantom provenance_id/agent/activity,
derived source and episode uuid -- the same phantom chat_persistence,
graphiti_client and contracts_v6 already refuse by demanding an
L/N/So base. The two musical combining stems U+1D165/U+1D16D (Mc,
render as nothing after a base) were also missing from _MC_VIRAMAS;
only the mixed-script check happened to refuse them.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.provenance_persistence import (
    _normalized_metadata, persist_provenance_metadata)

_PHANTOMS = ["$", "€", "£", "+", "^", "|", "~", "`", "$ €", "+^"]
_MUSICAL_STEMS = ["\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("label", _PHANTOMS)
@pytest.mark.parametrize("field", ["provenance_id", "provenance_activity",
                                   "provenance_agent"])
def test_currency_math_phantom_label_refused(field, label):
    with pytest.raises(ValueError):
        _normalized_metadata({field: label})


@pytest.mark.parametrize("label", _PHANTOMS)
def test_currency_math_phantom_source_id_refused(label):
    with pytest.raises(ValueError):
        _normalized_metadata({"derived_source_ids": ["src-1", label]})


@pytest.mark.parametrize("label", _PHANTOMS)
def test_currency_math_phantom_episode_uuid_refused(label):
    graphiti = SimpleNamespace(driver=SimpleNamespace(
        execute_query=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("driver must not be reached"))))
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(
            graphiti, label, {"provenance_id": "p1"}))


@pytest.mark.parametrize("stem", _MUSICAL_STEMS)
def test_musical_stem_twin_and_phantom_refused(stem):
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_agent": "agent" + stem})
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_agent": stem})
    with pytest.raises(ValueError):
        _normalized_metadata({"provenance_id": "prov" + stem})
    with pytest.raises(ValueError):
        _normalized_metadata({"derived_source_ids": ["src-1" + stem]})


def test_honest_labels_still_pass():
    # Currency/math beside a real base, So symbols, Cyrillic, accented
    # Latin, digits and Devanagari Mc vowel signs stay legitimate.
    for agent in ["$100", "☀", "❤", "café", "Велан", "42", "का",
                  "prov:summary:1", "agent-1", "🌿 agent"]:
        assert _normalized_metadata(
            {"provenance_agent": agent})["provenance_agent"] == agent
    out = _normalized_metadata({
        "provenance_id": "prov:summary:1",
        "derived_source_ids": ["src-1", "$100"],
    })
    assert out["derived_source_ids"] == ["src-1", "$100"]
