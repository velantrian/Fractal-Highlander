"""Provenance phantom labels/sources + double-space identity twins.

core.provenance was the outlier among identity modules: no visible-base
(L/N/So) requirement, so agent/activity/source "..." / "$" / "---" /
a lone Mc vowel sign attested provenance nobody can read back, and
"velan  agent" (double space) minted a parallel provenance id beside
"velan agent" while rendering the same. Refuse, never fold.
"""
import pytest

from core.provenance import build_provenance_record, provenance_id

BASE = dict(kind="summary", source_ids=["ep-1"], activity="summarize",
            agent="velan")

PHANTOMS = ["...", "$", "€", "---", "___", "+", "\u093e", "?!"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_agent_refused(phantom):
    with pytest.raises(ValueError):
        build_provenance_record(**{**BASE, "agent": phantom})


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_activity_refused(phantom):
    with pytest.raises(ValueError):
        build_provenance_record(**{**BASE, "activity": phantom})


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_source_refused(phantom):
    with pytest.raises(ValueError):
        build_provenance_record(**{**BASE, "source_ids": [phantom]})


@pytest.mark.parametrize("field", ["agent", "activity"])
def test_double_space_label_twin_refused(field):
    with pytest.raises(ValueError):
        build_provenance_record(**{**BASE, field: "velan  agent"})


def test_double_space_via_provenance_id_refused():
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["ep-1"],
                      activity="summarize", agent="velan  agent")


def test_honest_labels_still_valid():
    rec = build_provenance_record(
        kind="summary", source_ids=["ep-1", "☀-2", "$100"],
        activity="summarize café", agent="Велан agent")
    assert rec["agent"] == "Велан agent"
    assert rec["source_ids"] == ["$100", "ep-1", "☀-2"]
    # Single-space multi-word and So-only agent stay legal (sibling policy).
    assert build_provenance_record(**{**BASE, "agent": "☀"})["agent"] == "☀"
    # Deterministic: same honest input, same id.
    assert (build_provenance_record(**BASE)["provenance_id"]
            == build_provenance_record(**BASE)["provenance_id"])
