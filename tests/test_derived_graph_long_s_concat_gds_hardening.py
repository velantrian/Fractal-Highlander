"""Long-s status/relation twins and concatenated GDS write names.

``"ſ".upper()`` is ``"S"``, so ``"ſupported"`` attested SUPPORTED and
``"ſupports"`` attested a SUPPORTS edge although neither is the ASCII
name the contract speaks.  Likewise the GDS planner split camelCase
but an all-lowercase concatenation (``pagerankwrite``, ``graphdrop``,
``gds.graph.projectcypher``) carried a state-changing word past the
segment check, and plain synonyms (upsert/merge/insert/truncate)
planned as read-side.
"""

import pytest

from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    build_evidence_topology,
    explain_causal_hypothesis,
    plan_gds_analysis,
)


def _hypothesis(status):
    return CausalHypothesis(
        "cause-a", "effect-b", "method", ConfidenceProfile(),
        status=status, supporting_episode_ids=("e1",),
        contradicting_episode_ids=("e2",),
    )


@pytest.mark.parametrize("status", ["ſupported", "ſUPPORTED", "inconcluſive"])
def test_long_s_status_refused(status):
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hypothesis(status))


@pytest.mark.parametrize("relation", ["ſupports", "ſupersedes", "ſUPPORTS"])
def test_long_s_relation_refused(relation):
    with pytest.raises(ValueError):
        build_evidence_topology(claim_id="c1", relations=[(relation, "e1")])


@pytest.mark.parametrize("mode", ["ſtream", "ſtats"])
def test_long_s_mode_refused(mode):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm="gds.louvain", mode=mode)


@pytest.mark.parametrize("algorithm", [
    "pagerankwrite", "graphdrop", "modelstore", "dropgraph",
    "writenode", "gds.graph.projectcypher", "graphwritenode",
    "pagerankmutate", "nodeDeleteAll".lower(), "upsert", "merge",
    "insert", "truncate", "overwrite", "replace", "erase",
    "destroy", "gds.graph.upsert", "upsertNodes".lower(),
])
def test_concatenated_or_synonym_write_algorithm_refused(algorithm):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=algorithm)


@pytest.mark.parametrize("algorithm", [
    "gds.pageRank", "gds.louvain", "gds.leiden", "gds.betweenness",
    "gds.closeness", "gds.labelPropagation", "gds.weaklyConnectedComponents",
    "gds.nodeSimilarity", "gds.triangleCount", "gds.localClusteringCoefficient",
    "gds.eigenvector", "gds.articleRank", "gds.degreeCentrality", "gds.node2vec",
    "gds.randomWalk", "gds.deltaStepping", "gds.spanningTree", "gds.steinerTree",
    "gds.modularityOptimization", "gds.topologicalSort", "gds.allShortestPaths",
    "gds.bellmanFord", "gds.shortestPath", "gds.kmeans", "gds.constraintScore",
])
def test_honest_read_algorithms_stay_legal(algorithm):
    assert plan_gds_analysis(algorithm=algorithm)["algorithm"] == algorithm


def test_honest_ascii_status_and_relation_stay_legal():
    assert explain_causal_hypothesis(_hypothesis("supported"))["status"] == "SUPPORTED"
    topology = build_evidence_topology(claim_id="c1", relations=[("supports", "e1")])
    assert topology["edges"] == [{"relation": "SUPPORTS", "target_id": "e1"}]
