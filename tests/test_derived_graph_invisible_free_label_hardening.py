"""Invisible-suffix / punctuation-only hardening for core/derived_graph.py.

Probed 2026-12-15: free labels (method/activity/agent/lag/confounders)
accepted an invisible suffix — Khmer inherent vowel U+17B4/U+17B5,
combining grapheme joiner U+034F, variation selectors — so a
"rain\\u17b4" confounder rendered as the cause yet dodged the
confounder-is-cause check; punctuation-only labels ("...", "///")
attested a phantom method/agent/identifier; the GDS planner accepted
pageRankWrite2 / gds.graph.drop2 / "w.r.i.t.e" as read-side plans.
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

INVISIBLE_SUFFIXES = ["\u17b4", "\u17b5", "\u034f", "\ufe00", "\ufe0f",
                      "\U000e0100", "\u2800", "\ufffc"]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_invisible_suffix_free_labels_refused(suffix):
    with pytest.raises(ValueError):
        explain_causal_hypothesis(CausalHypothesis(
            "rain", "flood", "method" + suffix, ConfidenceProfile()))
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=["e1"],
            activity="act" + suffix, agent="ag")
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=["e1"],
            activity="act", agent="ag" + suffix)
    # The confounder twin of the cause itself.
    with pytest.raises(ValueError):
        explain_causal_hypothesis(CausalHypothesis(
            "rain", "flood", "m", ConfidenceProfile(),
            confounders=("rain" + suffix,)))


@pytest.mark.parametrize("bad", ["...", "///", "---", "?!.", "—", "·"])
def test_punctuation_only_labels_refused(bad):
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id=bad, source_episode_ids=["e1"],
            activity="act", agent="ag")
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=["e1"],
            activity=bad, agent="ag")
    with pytest.raises(ValueError):
        explain_causal_hypothesis(CausalHypothesis(
            "rain", "flood", "m", ConfidenceProfile(),
            confounders=(bad,)))


@pytest.mark.parametrize("alg", [
    "pageRankWrite2", "graphDrop2", "gds.graph.drop2", "pagerank.write2",
    "project2", "load2", "train2", "set2", "delete2", "create2",
    "w.r.i.t.e", "d-r-o-p", "writ.e",
])
def test_gds_blocked_word_digit_or_split_refused(alg):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=alg)


def test_visible_labels_and_read_side_gds_kept():
    out = explain_causal_hypothesis(CausalHypothesis(
        "café", "итог", "метод v1.2 🌿", ConfidenceProfile(),
        confounders=("дождь", "cafe\u0301-сезон")))
    assert out["method"] == "метод v1.2 🌿"
    # Emoji presentation selector after a symbol stays legitimate.
    sunny = explain_causal_hypothesis(CausalHypothesis(
        "a", "b", "метод v2 ☀️", ConfidenceProfile()))
    assert sunny["method"] == "метод v2 ☀️"
    lineage = build_provenance_lineage(
        derived_id="d-1", source_episode_ids=["e1"],
        activity="вывод!", agent="агент-2")
    assert lineage["wasGeneratedBy"] == "вывод!"
    topo = build_evidence_topology(
        claim_id="c1", relations=[("SUPPORTS", "e1")])
    assert topo["edges"][0]["target_id"] == "e1"
    for alg in ["gds.pageRank", "gds.node2vec",
                "gds.louvain", "gds.triangleCount"]:
        assert plan_gds_analysis(algorithm=alg)["algorithm"] == alg
