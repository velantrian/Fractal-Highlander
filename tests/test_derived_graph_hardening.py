import math

import pytest

from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    DerivedStatus,
    build_evidence_topology,
    build_provenance_lineage,
    explain_causal_hypothesis,
    plan_gds_analysis,
)


def _hypothesis(**overrides):
    base = dict(
        cause_id="a",
        effect_id="b",
        method="manual",
        confidence=ConfidenceProfile(),
    )
    base.update(overrides)
    return CausalHypothesis(**base)


def test_bare_string_collections_are_not_ingested_per_character():
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="c1", source_episode_ids="episode-1", activity="a", agent="g"
        )
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(confounders="seasonality"))
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(supporting_episode_ids="ep-1"))


def test_duplicates_do_not_inflate_evidence_and_conflicts_surface():
    lineage = build_provenance_lineage(
        derived_id="c1",
        source_episode_ids=["e1", "e1", " e1 ", "e2"],
        activity="a",
        agent="g",
    )
    assert lineage["wasDerivedFrom"] == ["e1", "e2"]
    result = explain_causal_hypothesis(
        _hypothesis(
            supporting_episode_ids=("e1", "e1"),
            contradicting_episode_ids=("e1",),
        )
    )
    assert result["supported_by"] == ["e1"]
    assert result["evidence_conflicts"] == ["e1"]
    topology = build_evidence_topology(
        claim_id="c1",
        relations=[("SUPPORTS", "e1"), ("supports", "e1"), ("CONTRADICTS", "e1")],
    )
    assert len(topology["edges"]) == 2
    assert topology["evidence_conflicts"] == ["e1"]


def test_self_reference_is_rejected_everywhere():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(cause_id=" a ", effect_id="a"))
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="e1", source_episode_ids=["e1"], activity="a", agent="g"
        )
    with pytest.raises(ValueError):
        build_evidence_topology(claim_id="c1", relations=[("SUPPORTS", " c1 ")])


def test_settled_status_requires_evidence_on_its_side():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(status=DerivedStatus.SUPPORTED))
    with pytest.raises(ValueError):
        explain_causal_hypothesis(
            _hypothesis(
                status=DerivedStatus.CONTRADICTED,
                supporting_episode_ids=("e1",),
            )
        )
    ok = explain_causal_hypothesis(
        _hypothesis(status="supported", supporting_episode_ids=("e1",))
    )
    assert ok["status"] == "SUPPORTED"


def test_confidence_rejects_non_finite_and_non_numeric():
    for bad in (math.inf, -math.inf, math.nan, True, "0.9", None):
        with pytest.raises(ValueError):
            ConfidenceProfile(source_quality=bad)
    # Finite out-of-range values still clamp, as before.
    assert ConfidenceProfile(source_quality=2.0).normalized()["source_quality"] == 1.0


def test_labels_reject_control_characters_and_non_strings():
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="c1", source_episode_ids=["e1"], activity="a\nFORGED", agent="g"
        )
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="c1", source_episode_ids=[123], activity="a", agent="g"
        )


def test_gds_plan_blocks_state_changing_algorithms_and_punctuation():
    for bad in ("gds.graph.drop", "louvain.write", "graph-create", "louvain') YIELD x //"):
        with pytest.raises(ValueError):
            plan_gds_analysis(algorithm=bad)
    assert plan_gds_analysis(algorithm="gds.shortestPath")["algorithm"] == "gds.shortestPath"
    assert plan_gds_analysis(algorithm="gds.louvain")["mode"] == "stream"
