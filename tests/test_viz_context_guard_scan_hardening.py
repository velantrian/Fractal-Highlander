"""Viz export bounded scan + context receipt dirty-input hardening.

Found 2026-12-15: export scanned driver records unbounded (an infinite
iterable hangs the sync loop, no outer timeout can fire), duplicate
uuid silently overwrote the first node, bool edge endpoint matched
node "True" via str(); receipt recorded source_ids="abc" per character
and dict by keys, 100k ids unbounded, max_tokens=inf crashed
OverflowError and True attested 1, mutated surrogate text crashed the
hash, 100k/bidi source-count keys attested verbatim.
"""

import itertools
from types import SimpleNamespace

import pytest

from core.context_guard import build_context_receipt
from core.types import ContextResult
from visualization.visualization_export import export_graph_for_vis


def _ctx(**kw):
    base = dict(text="hello", token_estimate=5, sources={"episodes": 1},
                source_ids=["u1"])
    base.update(kw)
    return ContextResult(**base)


def test_receipt_source_ids_string_not_per_character():
    with pytest.raises(TypeError):
        build_context_receipt(query="q", context=_ctx(), source_ids="abc")
    with pytest.raises(TypeError):
        build_context_receipt(query="q", context=_ctx(), source_ids={"x": 1})


def test_receipt_source_ids_dirty_dropped_not_coerced():
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=[None, True, 123, " u2 ", "u2"])
    assert receipt.source_ids == ["u2"]


def test_receipt_source_ids_bounded():
    with pytest.raises(ValueError):
        build_context_receipt(
            query="q", context=_ctx(),
            source_ids=[f"u{i}" for i in range(100_000)])


@pytest.mark.parametrize("value,expected", [
    (float("inf"), 0), (float("nan"), 0), (True, 0), ("5", 0),
    (10**30, 10**9), (-5, 0), (42, 42),
])
def test_receipt_token_bound_never_crashes_or_lies(value, expected):
    receipt = build_context_receipt(query="q", context=_ctx(), max_tokens=value)
    assert receipt.max_tokens == expected


def test_receipt_survives_mutated_context():
    ctx = _ctx()
    ctx.text = "bad\ud800text"
    ctx.token_estimate = float("inf")
    ctx.failed_scopes = "knowledge"  # one scope, not its characters
    ctx.sources = {"a" * 100_000: 5, "b\u202ec": 3, "ok": 10**30}
    receipt = build_context_receipt(query="q", context=ctx)
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.reason == "failed scopes: knowledge"
    assert receipt.token_estimate == 0
    assert receipt.source_counts == {"ok": 0}


class _Driver:
    def __init__(self, nodes, edges=()):
        self.nodes, self.edges, self.calls = nodes, edges, 0

    async def execute_query(self, query, **kwargs):
        self.calls += 1
        return SimpleNamespace(records=self.nodes if self.calls == 1 else self.edges)


def _node(uuid, **over):
    rec = {"uuid": uuid, "name": f"N{uuid}", "labels": ["Entity"],
           "group_id": "g", "summary": "s"}
    rec.update(over)
    return rec


@pytest.mark.asyncio
async def test_viz_infinite_driver_records_bounded():
    gen = (_node(f"u{i}") for i in itertools.count())
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver(gen)), limit=5)
    assert data["statistics"]["total_nodes"] == 5
    assert data["skipped_records"] == 5  # scanned 2*limit, rest never read


@pytest.mark.asyncio
async def test_viz_duplicate_uuid_keeps_first_and_counts_skipped():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver([
            _node(1, name="int-one"), _node("1", name="str-one"),
            _node(" u2 "), _node("u2"),
        ])), limit=10)
    assert [n["label"] for n in data["nodes"]] == ["int-one", "Nu2"]
    assert data["skipped_records"] == 2


@pytest.mark.asyncio
async def test_viz_string_records_container_is_one_malformed():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver("abcdef")), limit=10)
    assert data["statistics"]["total_nodes"] == 0
    assert data["skipped_records"] == 1


@pytest.mark.asyncio
async def test_viz_bool_edge_endpoint_does_not_match_true_node():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver(
            [_node("True")],
            edges=[{"source": True, "target": "True", "type": "X", "fact": "f"}],
        )), limit=10)
    assert data["edges"] == []
    assert data["skipped_records"] == 1
