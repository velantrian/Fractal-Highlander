"""Twin uuids / twin facts / hub re-cleaning in context_builder.

2026-12-16 probe: ep1->epl rendered as a self-fact, twin endpoint
nodes epO="Ada" / ep0="Eve" (and case twins EP1/ep1) both spoke
conflicting facts for one identity, a Cyrillic-А twin fact printed
beside the honest line, and a hub node with a 60k summary was
re-cleaned on every edge (~525 ms/build). Twin uuids are an identity
conflict (neither spelling speaks, never folded); rendered facts
dedupe by case-preserving skeleton; node text is cached per build
and _one_line stops scanning once the cap is provably exceeded.
"""
import time

import pytest

from queries.context_builder import _fact_key, _one_line, build_agent_context


class _Edge:
    def __init__(self, src, tgt, rel="RELATES_TO"):
        self.source_node_uuid = src
        self.target_node_uuid = tgt
        self.relationship_type = rel
        self.group_id = "personal"
        self.deleted = False
        self.erasure_quarantined = False
        self.erasure_quarantine = None
        self.invalid_at = None
        self.expired_at = None
        self.valid_at = None


class _Res:
    def __init__(self, edges=None, records=None):
        self.edges = edges or []
        self.records = records or []


def _record(uuid, name, summary=None):
    return {
        "uuid": uuid, "labels": ["Entity"], "name": name,
        "summary": summary, "content": None, "episode_body": None,
        "deleted": False, "erasure_quarantined": False,
        "erasure_quarantine": None, "group_id": "personal",
    }


class _Driver:
    def __init__(self, rows):
        self.rows = rows

    async def execute_query(self, query, **kwargs):
        wanted = set(kwargs.get("uuids", []))
        return _Res(records=[r for r in self.rows if r["uuid"] in wanted])


class _Graphiti:
    def __init__(self, edges, rows):
        self._edges = edges
        self.driver = _Driver(rows)

    async def search_(self, **kwargs):
        return _Res(edges=self._edges)


@pytest.mark.asyncio
@pytest.mark.parametrize("src,tgt", [
    ("ep1", "epl"), ("epO", "ep0"), ("ace1", "\u0430\u0441\u04351"),
    ("EP1", "ep1"), ("hub1", "hub1"),
])
async def test_twin_self_loop_renders_nothing(src, tgt):
    g = _Graphiti([_Edge(src, tgt)],
                  [_record(src, "Ada"), _record(tgt, "Ada")])
    assert await build_agent_context(g, "Ada") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", [("epO", "ep0"), ("EP1", "ep1"),
                                 ("log1", "logl")])
async def test_twin_endpoint_nodes_neither_speaks(a, b):
    g = _Graphiti(
        [_Edge("hub1", a), _Edge("hub1", b)],
        [_record("hub1", "Hub"), _record(a, "Ada"), _record(b, "Eve")])
    assert await build_agent_context(g, "Hub") is None


@pytest.mark.asyncio
async def test_honest_fact_beside_twin_conflict_still_speaks():
    g = _Graphiti(
        [_Edge("hub1", "epO"), _Edge("hub1", "ep0"), _Edge("hub1", "ok1")],
        [_record("hub1", "Hub"), _record("epO", "Ada"),
         _record("ep0", "Eve"), _record("ok1", "Bob")])
    ctx = await build_agent_context(g, "Hub")
    assert ctx is not None
    assert "- Hub RELATES_TO Bob" in ctx
    assert "Ada" not in ctx and "Eve" not in ctx


@pytest.mark.asyncio
async def test_cyrillic_twin_fact_prints_once():
    g = _Graphiti(
        [_Edge("hub1", "n1"), _Edge("hub1", "n2")],
        [_record("hub1", "Hub"), _record("n1", "Ada"),
         _record("n2", "\u0410da")])
    ctx = await build_agent_context(g, "Hub")
    assert ctx is not None and ctx.count("- Hub") == 1


@pytest.mark.asyncio
async def test_distinct_controls_still_render():
    # S/5 stay distinct; honest case in fact text stays distinct.
    g = _Graphiti(
        [_Edge("hub1", "s5"), _Edge("hub1", "55"),
         _Edge("hub1", "n1"), _Edge("hub1", "n2")],
        [_record("hub1", "Hub"), _record("s5", "Ada"),
         _record("55", "Bob"), _record("n1", "Polish"),
         _record("n2", "polish")])
    ctx = await build_agent_context(g, "Hub")
    assert ctx is not None and ctx.count("- Hub") == 4


def test_fact_key_folds_twins_keeps_case():
    assert _fact_key("- Hub RELATES_TO Ada") == \
        _fact_key("- Hub RELATES_TO \u0410da")
    assert _fact_key("- Ada1 RELATES_TO Hub") == \
        _fact_key("- Adal RELATES_TO Hub")
    assert _fact_key("- Polish RELATES_TO Hub") != \
        _fact_key("- polish RELATES_TO Hub")


def test_one_line_early_stop_matches_full_scan_cases():
    assert _one_line("word " * 12000, 240) == \
        ("word " * 48).rstrip() + "..."
    assert _one_line("a\u0301" * 5000, 240) == "\u00e1" * 240 + "..."
    assert _one_line(" " * 70000 + "Alice", 240) is None
    assert _one_line("unknown", 240) is None
    assert _one_line("!" * 5000, 240) == "!" * 240 + "..."
    assert _one_line("Ada Lovelace", 240) == "Ada Lovelace"


@pytest.mark.asyncio
async def test_hub_node_not_recleaned_per_edge():
    big = ("word " * 12000) + "tail"
    edges = [_Edge("hub1", f"n{i}") for i in range(50)]
    rows = [_record("hub1", "Hub", summary=big)] + [
        _record(f"n{i}", f"Node{i}") for i in range(50)]
    g = _Graphiti(edges, rows)
    start = time.perf_counter()
    for _ in range(20):
        ctx = await build_agent_context(g, "Hub", "full")
    per_build_ms = (time.perf_counter() - start) / 20 * 1000
    assert ctx is not None and ctx.count("\n- ") >= 40
    # Was ~525 ms/build before cache + early stop; generous bound for
    # loaded CI while still catching a per-edge re-clean regression.
    assert per_build_ms < 100
