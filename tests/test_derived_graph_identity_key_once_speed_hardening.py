"""Identity keys computed once per label/edge in derived_graph.

Speed pass 2026-12-17: build_evidence_topology recomputed the same
_identity_key (four translates + NFKC + casefold) five times per target
and the claim's key on every edge; explain/lineage recomputed keys that
_label_list had already derived for dedupe.  At the 1000-item caps that
repeated work was roughly half the build.  These tests pin the linear
call bound (monkeypatched counter, no wall-clock flakiness) and the
unchanged semantics: dedupe, conflicts, self-reference twins.
"""
import core.derived_graph as dg
from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    DerivedStatus,
    build_evidence_topology,
    build_provenance_lineage,
    explain_causal_hypothesis,
)


def _counting(monkeypatch):
    calls = []
    real = dg._identity_key
    def counted(value):
        calls.append(value)
        return real(value)
    monkeypatch.setattr(dg, "_identity_key", counted)
    return calls


def test_topology_identity_key_once_per_edge(monkeypatch):
    calls = _counting(monkeypatch)
    rels = [("SUPPORTS", f"ep-{i}") for i in range(200)]
    out = build_evidence_topology(claim_id="claim-1", relations=rels)
    assert len(out["edges"]) == 200
    # 1 claim + 1 per edge, never the old 5-per-edge + claim-per-edge.
    assert len(calls) <= 201


def test_explain_identity_key_once_per_label(monkeypatch):
    calls = _counting(monkeypatch)
    hyp = CausalHypothesis(
        cause_id="cause-1", effect_id="effect-1", method="m",
        confidence=ConfidenceProfile(.5, .5, .5, .5, .5, 0),
        status=DerivedStatus.SUPPORTED,
        confounders=tuple(f"conf-{i}" for i in range(100)),
        supporting_episode_ids=tuple(f"ep-{i}" for i in range(100)),
        contradicting_episode_ids=tuple(f"cx-{i}" for i in range(100)),
    )
    explain_causal_hypothesis(hyp)
    # cause + effect + each kept label once.
    assert len(calls) <= 302


def test_lineage_identity_key_once_per_source(monkeypatch):
    calls = _counting(monkeypatch)
    build_provenance_lineage(
        derived_id="d1",
        source_episode_ids=[f"ep-{i}" for i in range(200)],
        activity="a", agent="g",
    )
    assert len(calls) <= 201


def test_topology_conflicts_and_dedupe_unchanged():
    out = build_evidence_topology(claim_id="claim-1", relations=[
        ("SUPPORTS", "ep-1"), ("CONTRADICTS", "EP-1"),
        ("SUPPORTS", "ep-1"), ("SUPPORTS", "l1"), ("CONTRADICTS", "I1"),
    ])
    assert out["evidence_conflicts"] == ["ep-1", "l1"]
    assert len(out["edges"]) == 4  # duplicate edge is not extra evidence


def test_topology_self_twin_still_refused():
    try:
        build_evidence_topology(claim_id="l1", relations=[("SUPPORTS", "I1")])
    except ValueError as exc:
        assert "itself" in str(exc)
    else:
        raise AssertionError("self-twin evidence accepted")


def test_explain_conflicts_and_confounder_twin_unchanged():
    hyp = CausalHypothesis(
        cause_id="cause-1", effect_id="effect-1", method="m",
        confidence=ConfidenceProfile(.5, .5, .5, .5, .5, .1),
        status=DerivedStatus.SUPPORTED,
        confounders=("rain", "Rain", "snow"),
        supporting_episode_ids=("ep-1", "ep-2"),
        contradicting_episode_ids=("EP-2", "cx-1"),
    )
    out = explain_causal_hypothesis(hyp)
    assert out["evidence_conflicts"] == ["ep-2"]
    assert out["confounders"] == ["rain", "snow"]
    twin = CausalHypothesis(
        cause_id="cause-1", effect_id="effect-1", method="m",
        confidence=ConfidenceProfile(.5, .5, .5, .5, .5, 0),
        confounders=("CAUSE-1",),
    )
    try:
        explain_causal_hypothesis(twin)
    except ValueError as exc:
        assert "confounder" in str(exc)
    else:
        raise AssertionError("cause-as-confounder twin accepted")
