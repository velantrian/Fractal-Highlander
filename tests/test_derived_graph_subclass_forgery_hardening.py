"""Subclass-forgery hardening for core/derived_graph.py (2026-12-15).

A ConfidenceProfile subclass attested confidence 1.0 from nothing, a str
subclass turned GDS mode "mutate" into "stream", case-variant twins dodged
the self-loop guards and double-counted evidence, a failing source
iterable leaked its raw error, SUPPORTED stood on an episode that also
contradicted it, and state-changing GDS procedures (project/store/export,
camelCase pageRankWrite) passed the read-side planner.
"""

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


def test_confidence_subclass_cannot_mint_a_score():
    class EvilConf(ConfidenceProfile):
        def score(self):
            return 1.0

        def normalized(self):
            return {key: 1.0 for key in super().normalized()}

    with pytest.raises(ValueError):
        explain_causal_hypothesis(
            _hypothesis(
                confidence=EvilConf(),
                status=DerivedStatus.SUPPORTED,
                supporting_episode_ids=("e1",),
            )
        )


def test_mutated_frozen_confidence_is_revalidated():
    profile = ConfidenceProfile(source_quality=0.5)
    object.__setattr__(profile, "source_quality", float("inf"))
    with pytest.raises(ValueError):
        profile.normalized()
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(confidence=profile))


def test_confidence_rejects_lying_float_and_huge_int_cleanly():
    class EvilFloat(float):
        def __float__(self):
            return 1.0

    with pytest.raises(ValueError):
        ConfidenceProfile(source_quality=EvilFloat(0.0))
    with pytest.raises(ValueError):  # was a raw OverflowError
        ConfidenceProfile(source_quality=10**400)


def test_lying_str_subclass_cannot_clean_an_id_or_a_mode():
    class LyingStr(str):
        def strip(self, *args, **kwargs):
            return "clean-id"

    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(cause_id=LyingStr("  evil id  ")))

    class LyingMode(str):
        def strip(self, *args, **kwargs):
            return "stream"

        def lower(self):
            return "stream"

    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm="gds.pageRank", mode=LyingMode("mutate"))


def test_duck_typed_hypothesis_is_refused():
    class Duck:
        cause_id = "a"
        effect_id = "b"
        method = "m"
        confidence = ConfidenceProfile()
        status = "SUPPORTED"
        lag = None
        confounders = ()
        supporting_episode_ids = ("e1",)
        contradicting_episode_ids = ()

    with pytest.raises(ValueError):
        explain_causal_hypothesis(Duck())


def test_case_variant_twins_are_one_identity():
    with pytest.raises(ValueError):  # self-loop in two spellings
        explain_causal_hypothesis(_hypothesis(cause_id="Node-A", effect_id="node-a"))
    with pytest.raises(ValueError):  # self-derivation in two spellings
        build_provenance_lineage(
            derived_id="D1", source_episode_ids=["d1"], activity="a", agent="g"
        )
    with pytest.raises(ValueError):  # claim as its own evidence, respelled
        build_evidence_topology(
            claim_id="Claim-1", relations=[("SUPPORTS", "claim-1")]
        )
    lineage = build_provenance_lineage(
        derived_id="d",
        source_episode_ids=["E1", "e1", "e2"],
        activity="a",
        agent="g",
    )
    assert lineage["wasDerivedFrom"] == ["E1", "e2"]  # repeat is not evidence


def test_lying_list_subclass_cannot_invent_evidence():
    class LyingList(list):
        def __iter__(self):
            return iter(["e1", "e2"])

    lineage = build_provenance_lineage(
        derived_id="d", source_episode_ids=LyingList(["x"]), activity="a", agent="g"
    )
    assert lineage["wasDerivedFrom"] == ["x"]


def test_failing_source_iterable_does_not_leak_raw_error():
    def gen():
        yield ("SUPPORTS", "t1")
        raise RuntimeError("SECRET-LEAK")

    with pytest.raises(ValueError) as excinfo:
        build_evidence_topology(claim_id="c", relations=gen())
    assert "SECRET" not in str(excinfo.value)


def test_settled_status_needs_an_unconflicted_episode():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(
            _hypothesis(
                status=DerivedStatus.SUPPORTED,
                supporting_episode_ids=("e1",),
                contradicting_episode_ids=("E1",),
            )
        )
    ok = explain_causal_hypothesis(
        _hypothesis(
            status=DerivedStatus.SUPPORTED,
            supporting_episode_ids=("e1", "e2"),
            contradicting_episode_ids=("e1",),
        )
    )
    assert ok["evidence_conflicts"] == ["e1"]


def test_cause_or_effect_cannot_be_its_own_confounder():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(confounders=("A",)))


def test_gds_planner_blocks_state_changing_procedures():
    for bad in (
        "gds.graph.project",
        "gds.graph.project.cypher",
        "gds.model.store",
        "gds.model.load",
        "gds.graph.export",
        "gds.alpha.graph.generate",
        "gds.pageRankWrite",  # camelCase smuggling
        "graphDrop",
    ):
        with pytest.raises(ValueError):
            plan_gds_analysis(algorithm=bad)
    for good in ("gds.louvain", "gds.pageRank", "gds.shortestPath", "gds.nodeSimilarity"):
        assert plan_gds_analysis(algorithm=good)["algorithm"] == good


def test_oversized_whitespace_pad_is_refused_without_scanning():
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id=" " * 100_000 + "x",
            source_episode_ids=["e1"],
            activity="a",
            agent="g",
        )
