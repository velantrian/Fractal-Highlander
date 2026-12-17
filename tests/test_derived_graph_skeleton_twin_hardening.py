"""Visual-twin identity in derived_graph (2026-12-16).

Cause "l1" beside effect "I1" (or "O0"/"00", Latin "a"/Cyrillic "а")
dodged the self-loop guard; supporting "l1" beside contradicting "I1"
hid the evidence conflict and let SUPPORTED stand on the contradicting
twin; twin episode ids double-counted evidence; a twin confounder hid
from the cause check; lineage/topology self-reference wore a twin.
Identity is now the Observer/access_gate skeleton; stored labels stay
verbatim and a singleton twin-shaped id stays valid.
"""
import pytest

from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    DerivedStatus,
    build_evidence_topology,
    build_provenance_lineage,
    explain_causal_hypothesis,
)


def _hyp(**kw):
    base = dict(cause_id="cause", effect_id="effect", method="m",
                confidence=ConfidenceProfile())
    base.update(kw)
    return CausalHypothesis(**base)


@pytest.mark.parametrize("pair", [
    ("l1", "I1"), ("O0", "00"), ("a", "а"), ("ace", "асе"),
    ("e1", "е1"), ("Ox", "Ох"), ("log1", "logl"),
])
def test_twin_cause_effect_is_self_loop(pair):
    with pytest.raises(ValueError, match="must differ"):
        explain_causal_hypothesis(_hyp(cause_id=pair[0], effect_id=pair[1]))


def test_supporting_twin_of_contradicting_is_conflict_not_supported():
    with pytest.raises(ValueError, match="SUPPORTED requires"):
        explain_causal_hypothesis(_hyp(
            status=DerivedStatus.SUPPORTED,
            supporting_episode_ids=("l1",),
            contradicting_episode_ids=("I1",)))


def test_twin_episode_ids_dedupe_first_wins():
    out = explain_causal_hypothesis(_hyp(
        supporting_episode_ids=("l1", "I1", "O0", "00", "ep2")))
    assert out["supported_by"] == ["l1", "O0", "ep2"]


def test_conflict_surfaced_for_twin_episode():
    out = explain_causal_hypothesis(_hyp(
        supporting_episode_ids=("l1", "ep9"),
        contradicting_episode_ids=("I1",)))
    assert out["evidence_conflicts"] == ["l1"]


def test_twin_confounder_of_cause_refused():
    with pytest.raises(ValueError, match="own confounder"):
        explain_causal_hypothesis(_hyp(cause_id="l1", confounders=("I1",)))


def test_lineage_self_twin_refused():
    with pytest.raises(ValueError, match="derived from itself"):
        build_provenance_lineage(derived_id="l1", source_episode_ids=["I1"],
                                 activity="a", agent="g")


def test_topology_self_twin_refused_and_conflict_surfaced():
    with pytest.raises(ValueError, match="evidence for itself"):
        build_evidence_topology(claim_id="l1",
                                relations=[("SUPPORTS", "I1")])
    out = build_evidence_topology(
        claim_id="c", relations=[("SUPPORTS", "l1"), ("CONTRADICTS", "I1")])
    assert out["evidence_conflicts"] == ["l1"]


def test_singleton_twin_shaped_and_distinct_lookalikes_stay_valid():
    out = explain_causal_hypothesis(_hyp(
        cause_id="l1", effect_id="S5",
        supporting_episode_ids=("o1", "S5x", "Z2", "B8")))
    assert out["cause_id"] == "l1"
    assert out["supported_by"] == ["o1", "S5x", "Z2", "B8"]
