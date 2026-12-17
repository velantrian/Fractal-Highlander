"""Separator twins in provenance / derived-graph identifiers.

Probed 2026-12-16: all 58 path/bracket look-alikes and all 170
box/block glyphs were accepted in every provenance field
(source_ids, agent, activity) and every derived-graph identifier
(derived_id, source_episode_ids, claim_id, evidence target), and
"ep"+U+2236+"1" beside source "ep:1" dodged the self-derivation
guard. ASCII ":" stays legal ("ep:1"); free labels stay free.
"""
import pytest

from core.derived_graph import build_evidence_topology, build_provenance_lineage
from core.provenance import build_provenance_record, provenance_id
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(
    IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | frozenset("/\\[]")
)


@pytest.mark.parametrize("glyph", TWINS)
def test_provenance_source_refuses_separator_twin(glyph):
    with pytest.raises(ValueError):
        build_provenance_record(
            kind="k", source_ids=[f"ep{glyph}1"], activity="act", agent="velan")


@pytest.mark.parametrize("glyph", TWINS)
def test_provenance_agent_refuses_separator_twin(glyph):
    with pytest.raises(ValueError):
        build_provenance_record(
            kind="k", source_ids=["ep1"], activity="act", agent=f"velan{glyph}x")


@pytest.mark.parametrize("glyph", TWINS)
def test_provenance_activity_refuses_separator_twin(glyph):
    with pytest.raises(ValueError):
        provenance_id(kind="k", source_ids=["ep1"], activity=f"act{glyph}x")


@pytest.mark.parametrize("glyph", TWINS)
def test_derived_id_refuses_separator_twin(glyph):
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id=f"d{glyph}1", source_episode_ids=["ep1"],
            activity="a", agent="v")


@pytest.mark.parametrize("glyph", TWINS)
def test_derived_source_refuses_separator_twin(glyph):
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=[f"ep{glyph}1"],
            activity="a", agent="v")


@pytest.mark.parametrize("glyph", TWINS)
def test_claim_and_target_refuse_separator_twin(glyph):
    with pytest.raises(ValueError):
        build_evidence_topology(
            claim_id=f"c{glyph}1", relations=[("SUPPORTS", "ep1")])
    with pytest.raises(ValueError):
        build_evidence_topology(
            claim_id="c1", relations=[("SUPPORTS", f"ep{glyph}1")])


def test_self_derivation_twin_no_longer_dodges_guard():
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="ep\u22361", source_episode_ids=["ep:1"],
            activity="a", agent="v")


def test_honest_spellings_stay_legal():
    record = build_provenance_record(
        kind="k", source_ids=["ep:1", "episode-2"], activity="read write",
        agent="Велан velan")
    assert record["source_ids"] == ["ep:1", "episode-2"]
    lineage = build_provenance_lineage(
        derived_id="claim:7", source_episode_ids=["episode:1"],
        activity="synthesis", agent="velan")
    assert lineage["entity"] == "claim:7"
    topology = build_evidence_topology(
        claim_id="claim:1", relations=[("SUPPORTS", "ep:1")])
    assert topology["edges"][0]["target_id"] == "ep:1"
