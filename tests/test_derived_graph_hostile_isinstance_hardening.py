"""Hostile __class__ on derived_graph surfaces (2026-12-17).

isinstance consults __class__, so a hostile property raising
RuntimeError/KeyboardInterrupt/SystemExit escaped verbatim with its
secret from every label, container, entry and status/relation surface
(probe 44/44), and a fake __class__ == str/list/tuple passed
classification then crashed the unbound base read with a raw TypeError.
Classification is now safe (_isinstance_safe mirror of
core/dedupe_review) and base reads fail closed to the same clean
ValueError; honest inputs are unchanged.
"""

import pytest

from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    build_evidence_topology,
    build_provenance_lineage,
    explain_causal_hypothesis,
    plan_gds_analysis,
)

SECRET = "SECRET-TOKEN-xyz"
EXCEPTIONS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class Hostile:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return Hostile()


def _fake(cls):
    class Fake:
        @property
        def __class__(self):
            return cls

    return Fake()


def _hypothesis(field, value):
    hypothesis = CausalHypothesis(
        cause_id="a1", effect_id="b1", method="m",
        confidence=ConfidenceProfile(0.5, 0.5, 0.5),
    )
    object.__setattr__(hypothesis, field, value)
    return hypothesis


@pytest.mark.parametrize("exc_type", EXCEPTIONS)
@pytest.mark.parametrize("surface", [
    "derived_id", "sources_container", "source_item", "activity",
    "relations_container", "relation_entry", "relation_name",
    "relation_target", "gds_algorithm", "gds_mode",
    "hyp_cause", "hyp_status", "hyp_confounders", "hyp_supporting_item",
])
def test_hostile_class_fails_closed_clean(exc_type, surface):
    hostile = _hostile(exc_type)
    calls = {
        "derived_id": lambda: build_provenance_lineage(
            derived_id=hostile, source_episode_ids=["ep1"],
            activity="a", agent="b"),
        "sources_container": lambda: build_provenance_lineage(
            derived_id="d1", source_episode_ids=hostile,
            activity="a", agent="b"),
        "source_item": lambda: build_provenance_lineage(
            derived_id="d1", source_episode_ids=[hostile],
            activity="a", agent="b"),
        "activity": lambda: build_provenance_lineage(
            derived_id="d1", source_episode_ids=["ep1"],
            activity=hostile, agent="b"),
        "relations_container": lambda: build_evidence_topology(
            claim_id="c1", relations=hostile),
        "relation_entry": lambda: build_evidence_topology(
            claim_id="c1", relations=[hostile]),
        "relation_name": lambda: build_evidence_topology(
            claim_id="c1", relations=[(hostile, "ep1")]),
        "relation_target": lambda: build_evidence_topology(
            claim_id="c1", relations=[("SUPPORTS", hostile)]),
        "gds_algorithm": lambda: plan_gds_analysis(algorithm=hostile),
        "gds_mode": lambda: plan_gds_analysis(
            algorithm="gds.pageRank.stream", mode=hostile),
        "hyp_cause": lambda: explain_causal_hypothesis(
            _hypothesis("cause_id", hostile)),
        "hyp_status": lambda: explain_causal_hypothesis(
            _hypothesis("status", hostile)),
        "hyp_confounders": lambda: explain_causal_hypothesis(
            _hypothesis("confounders", hostile)),
        "hyp_supporting_item": lambda: explain_causal_hypothesis(
            _hypothesis("supporting_episode_ids", (hostile,))),
    }
    with pytest.raises(ValueError) as caught:
        calls[surface]()
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("surface", [
    "fake_str_derived_id", "fake_list_sources", "fake_tuple_entry",
    "fake_list_entry", "fake_str_relation",
])
def test_fake_class_fails_closed_clean(surface):
    calls = {
        "fake_str_derived_id": lambda: build_provenance_lineage(
            derived_id=_fake(str), source_episode_ids=["ep1"],
            activity="a", agent="b"),
        "fake_list_sources": lambda: build_provenance_lineage(
            derived_id="d1", source_episode_ids=_fake(list),
            activity="a", agent="b"),
        "fake_tuple_entry": lambda: build_evidence_topology(
            claim_id="c1", relations=[_fake(tuple)]),
        "fake_list_entry": lambda: build_evidence_topology(
            claim_id="c1", relations=[_fake(list)]),
        "fake_str_relation": lambda: build_evidence_topology(
            claim_id="c1", relations=[(_fake(str), "ep1")]),
    }
    with pytest.raises(ValueError) as caught:
        calls[surface]()
    assert SECRET not in str(caught.value)


def test_honest_paths_unchanged():
    lineage = build_provenance_lineage(
        derived_id="d1", source_episode_ids=["ep1"],
        activity="synthesis", agent="velan")
    assert lineage["entity"] == "d1"
    assert lineage["wasDerivedFrom"] == ["ep1"]
    topology = build_evidence_topology(
        claim_id="c1", relations=[("SUPPORTS", "ep1")])
    assert topology["edges"] == [{"relation": "SUPPORTS", "target_id": "ep1"}]
    explained = explain_causal_hypothesis(_hypothesis("status", "HYPOTHESIS"))
    assert explained["status"] == "HYPOTHESIS"
