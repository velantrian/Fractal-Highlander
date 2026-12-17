"""GDS planner: skeleton twins of state-changing words.

2026-12-17 probe: the blocked-word check compared exact spellings,
so ``gds.graph.dr0p``, ``pageRankWr1te``, ``de1ete``, ``model.10ad``,
``wrlte`` and ``deiete`` planned as read-side although the rest of
Highlander folds l/I/1 and O/0 as one identity.  The check now folds
both sides the same way; S/5 and B/8 stay distinct.
"""

import pytest

from core.derived_graph import plan_gds_analysis


@pytest.mark.parametrize("algorithm", [
    "gds.graph.dr0p",
    "gds.pageRank.wr1te",
    "gds.pageRankWr1te",
    "gds.de1ete",
    "gds.model.10ad",
    "gds.model.st0re",
    "gds.graph.exp0rt",
    "gds.imp0rt",
    "gds.pub1ish",
    "gds.graph.pr0ject",
    "gds.rem0ve",
    "gds.wrlte",
    "gds.deiete",
    "gds.pubiish",
    "gds.ioad",
    "gds.wr1tenode",
    "gds.graphwr1te",
    "gds.pr0jectcypher",
    "gds.graph.drop",
    "gds.trainModel",
])
def test_skeleton_twin_write_names_refused(algorithm):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=algorithm)


@pytest.mark.parametrize("algorithm", [
    "gds.pageRank",
    "gds.louvain",
    "gds.leiden",
    "gds.nodeSimilarity",
    "gds.localClusteringCoefficient",
    "gds.constraintScore",
    "gds.graph.exists",
    "gds.graph.list",
    "gds.node2vec",
    # S/5 and B/8 are distinct in the central skeleton.
    "gds.s5",
    "gds.b8",
    "gds.up5ert",
    "gds.5et",
    "gds.cre8te",
])
def test_honest_read_names_still_plan(algorithm):
    plan = plan_gds_analysis(algorithm=algorithm)
    assert plan["algorithm"] == algorithm
    assert plan["writes_performed"] is False


def test_projection_twin_is_not_claimed_ephemeral():
    plan = plan_gds_analysis(
        algorithm="gds.pageRank", projection="ephemera1")
    assert plan["ephemeral"] is False
