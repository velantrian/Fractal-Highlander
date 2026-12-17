"""Visualization export skeleton-twin identity (2026-12-17 probe).

Node uuids were keyed exactly, so visual twins (epO/ep0, ep1/epl,
Latin ace / Cyrillic асе) exported as parallel nodes rendering as
one, each collecting its own edges; group twins split one partition
into two colours and respelled relation labels inflated total_edges.
First spelling stays verbatim, twins are skipped and counted, edge
matching stays exact (a dropped twin's edges never attach to the
first node). Same central skeleton as core/access_gate.
"""
from types import SimpleNamespace

import pytest

from visualization.visualization_export import export_graph_for_vis


class Driver:
    def __init__(self, nodes, edges=()):
        self.nodes, self.edges = nodes, list(edges)

    async def execute_query(self, query, **params):
        if "RETURN n.uuid as uuid" in query:
            return SimpleNamespace(records=self.nodes)
        return SimpleNamespace(records=self.edges)


def node(uuid, name="N", group="knowledge"):
    return {"uuid": uuid, "name": name, "labels": ["Entity"],
            "group_id": group, "summary": "s"}


async def run(nodes, edges=()):
    return await export_graph_for_vis(
        SimpleNamespace(driver=Driver(nodes, edges)), limit=50)


@pytest.mark.asyncio
@pytest.mark.parametrize("first,twin", [
    ("epO", "ep0"), ("ep1", "epl"), ("ep1", "epI"),
    ("ace", "асе"), ("EP1", "ep1"), ("log1", "logl"),
    ("data_o", "data_0"), ("B1", "В1"), ("H1", "Η1"),
])
async def test_twin_node_skipped_first_verbatim(first, twin):
    data = await run([node(first, "First"), node(twin, "Twin")])
    assert [n["id"] for n in data["nodes"]] == [first]
    assert data["nodes"][0]["label"] == "First"
    assert data["statistics"]["total_nodes"] == 1
    assert data["skipped_records"] == 1


@pytest.mark.asyncio
async def test_twin_edges_never_attach_to_first_node():
    data = await run(
        [node("epO"), node("ep0"), node("hub")],
        [{"source": "ep0", "target": "hub",
          "type": "RELATES_TO", "fact": "f"},
         {"source": "epO", "target": "hub",
          "type": "RELATES_TO", "fact": "f"}],
    )
    assert [n["id"] for n in data["nodes"]] == ["epO", "hub"]
    assert [(e["source"], e["target"]) for e in data["edges"]] == [
        ("epO", "hub")]
    # twin node + its edge both counted, nothing silently merged
    assert data["skipped_records"] == 2


@pytest.mark.asyncio
async def test_respelled_relation_label_is_one_edge():
    data = await run(
        [node("node-a"), node("node-b")],
        [{"source": "node-a", "target": "node-b",
          "type": "RELATES_TO", "fact": "same fact"},
         {"source": "node-a", "target": "node-b",
          "type": "RELATES_T0", "fact": "same fact"},
         {"source": "node-a", "target": "node-b",
          "type": "relates_to", "fact": "same fact"}],
    )
    assert data["statistics"]["total_edges"] == 1
    assert data["edges"][0]["label"] == "RELATES_TO"
    assert data["skipped_records"] == 2


@pytest.mark.asyncio
async def test_parallel_edge_different_fact_stays_distinct():
    data = await run(
        [node("node-a"), node("node-b")],
        [{"source": "node-a", "target": "node-b",
          "type": "RELATES_TO", "fact": "first fact"},
         {"source": "node-a", "target": "node-b",
          "type": "RELATES_T0", "fact": "second fact"}],
    )
    assert data["statistics"]["total_edges"] == 2


@pytest.mark.asyncio
async def test_group_twin_renders_first_spelling():
    data = await run([node("n1", group="personal"),
                      node("n2", group="pers0nal")])
    assert [n["group"] for n in data["nodes"]] == ["personal", "personal"]


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", [
    ("S5", "55"), ("burn", "bum"), ("admin-1", "admin-2"),
    ("node-a", "node-b"), ("ep2", "ep3"),
])
async def test_distinct_ids_stay_distinct(a, b):
    data = await run([node(a), node(b)])
    assert [n["id"] for n in data["nodes"]] == [a, b]
    assert data["skipped_records"] == 0


@pytest.mark.asyncio
async def test_singleton_twin_shaped_id_valid_exact_dup_skipped():
    data = await run([node("ep0"), node("ep0")])
    assert [n["id"] for n in data["nodes"]] == ["ep0"]
    assert data["skipped_records"] == 1
