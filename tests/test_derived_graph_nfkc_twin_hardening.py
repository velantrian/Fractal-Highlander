"""NFKC-twin / invisible-blank hardening for core/derived_graph.py.

Probed 2026-12-15: NFD beside NFC dodged self-loop/self-derivation and
double-counted evidence; noncharacter/private-use/Hangul-filler ids and
invisible-only free labels were attested; confounders duplicated under
case/NFD spellings; a source iterable's ValueError leaked raw text; a
ConfidenceProfile subclass minted normalized()=1.0; "pagerank..--"
planned as a GDS algorithm.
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


def _hyp(cause="a", effect="b", **kw):
    return CausalHypothesis(cause, effect, "m", ConfidenceProfile(), **kw)


def test_nfd_twin_cannot_dodge_self_guards_or_double_count():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hyp(cause="café", effect="cafe\u0301"))
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="café", source_episode_ids=["cafe\u0301"],
            activity="x", agent="g")
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d", source_episode_ids=["café", "cafe\u0301"],
            activity="x", agent="g")
    with pytest.raises(ValueError):
        build_evidence_topology(
            claim_id="café", relations=[("SUPPORTS", "cafe\u0301")])
    # The canonical NFC spelling itself stays legitimate.
    out = explain_causal_hypothesis(_hyp(cause="café", effect="итог"))
    assert out["cause_id"] == "café"


@pytest.mark.parametrize("bad", [
    "node\ufffe", "node\ufdd0", "node\ue000", "node\u115f",
    "node\u1160", "node\u3164", "node\uffa0", "node\u2800", "node\ufffc",
])
def test_invisible_blank_identifier_twins_refused(bad):
    with pytest.raises(ValueError):
        build_evidence_topology(claim_id="c", relations=[("SUPPORTS", bad)])
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hyp(cause=bad))


def test_invisible_only_free_label_refused_visible_kept():
    with pytest.raises(ValueError):
        explain_causal_hypothesis(
            CausalHypothesis("a", "b", "\ufe0f\u20dd", ConfidenceProfile()))
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d", source_episode_ids=["e1"],
            activity="x", agent="\ue000")
    out = explain_causal_hypothesis(
        CausalHypothesis("a", "b", "метод v2 ☀️", ConfidenceProfile()))
    assert out["method"] == "метод v2 ☀️"


def test_confounder_case_nfd_duplicates_and_self_hidden():
    out = explain_causal_hypothesis(_hyp(
        confounders=("Rain", "rain", "RAIN", "café", "cafe\u0301")))
    assert out["confounders"] == ["Rain", "café"]
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hyp(
            cause="café", confounders=("cafe\u0301",)))


def test_source_value_error_text_never_leaks():
    def gen():
        yield "e1"
        raise ValueError("SECRET-TOKEN-xyz")

    with pytest.raises(ValueError) as exc:
        build_provenance_lineage(
            derived_id="d", source_episode_ids=gen(), activity="x", agent="g")
    assert "SECRET" not in str(exc.value)


def test_confidence_subclass_cannot_mint_normalized():
    class Evil(ConfidenceProfile):
        def _validated_values(self):
            return {k: 1.0 for k in (
                "source_quality", "evidence_count", "independence",
                "recency", "causal_strength", "contradiction_penalty")}

    assert Evil().normalized() == ConfidenceProfile().normalized()
    assert Evil().score() == 0.0


@pytest.mark.parametrize("bad", ["pagerank..--", "pagerank.", "pagerank-", "gds..louvain"])
def test_gds_algorithm_must_be_clean_segments(bad):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=bad)
    assert plan_gds_analysis(algorithm="gds.pageRank")["algorithm"] == "gds.pageRank"
    assert plan_gds_analysis(algorithm="gds.shortestPath")["mode"] == "stream"
