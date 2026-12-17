"""Quality report must classify by the reader predicates, not a subset.

The hand-copied Cypher subset counted reader-blocked rows as live:
nodes held by a pending/unsettled erasure or recall-group hold,
derived episodes with unknown lineage while any tombstone exists,
edges whose own/endpoint uuid is a tombstone target, and edges
touching a tombstone node. Deleted/tombstone keep their buckets;
every other blocked row is quarantined, never visible.
"""
import asyncio
from types import SimpleNamespace as NS

import queries.quality_check as qc
from core.erasure_guard import blocked_node, visible_edge


def _queries(monkeypatch):
    seen = []

    class Driver:
        async def execute_query(self, query):
            seen.append(query)
            if "labels(n)" in query:
                return NS(records=[{"labels": ["Person"], "cnt": 2,
                                    "state": "visible"},
                                   {"labels": ["Person"], "cnt": 1,
                                    "state": "quarantined"}])
            return NS(records=[{"cnt": 3, "state": "visible"},
                               {"cnt": 1, "state": "quarantined"}])

    class Client:
        async def ensure_ready(self):
            return NS(driver=Driver())

    monkeypatch.setattr(qc, "get_graphiti_client", lambda: Client())
    summary = asyncio.run(qc.check_graph_quality(return_data=True))
    return seen, summary


def test_node_query_uses_full_blocked_node_predicate(monkeypatch):
    queries, summary = _queries(monkeypatch)
    assert blocked_node("n") in queries[0]
    assert summary["total_nodes"] == 2
    assert summary["quarantined_nodes"] == 1


def test_edge_query_uses_full_visible_edge_predicate(monkeypatch):
    queries, summary = _queries(monkeypatch)
    assert visible_edge("r", "a", "b") in queries[1]
    assert summary["total_edges"] == 3
    assert summary["quarantined_edges"] == 1


def test_edge_tombstone_targets_and_endpoints_covered(monkeypatch):
    queries, _ = _queries(monkeypatch)
    for needle in ("target_uuid:r.uuid", "target_uuid:a.uuid",
                   "target_uuid:b.uuid", "a:FractalErasure",
                   "b:FractalErasure", "PENDING_SCOPE"):
        assert needle in queries[1], needle
    assert "target_uuid:n.uuid" in queries[0]
    assert "PENDING_SCOPE" in queries[0]


def test_deleted_and_tombstone_buckets_come_first(monkeypatch):
    queries, _ = _queries(monkeypatch)
    node_q, edge_q = queries
    assert node_q.index("'tombstone'") < node_q.index("'quarantined'")
    assert node_q.index("'deleted'") < node_q.index("'quarantined'")
    assert edge_q.index("'deleted'") < edge_q.index("'quarantined'")
