"""safe_graphiti skeleton-twin hardening (2026-12-16 cycle).

Red probe: dedupe was casefold-only, so entities l1/I1, O0/00 and
all-Cyrillic асе beside Latin ace were delivered as two entities
rendering as one identity (dropped=0, status OK); edges differing
only by a twin source/target/relationship_type likewise doubled.
Fix: same visual-twin skeleton as Observer/access_gate as the dedupe
key; stored ids verbatim, singleton twin-shaped id stays valid.
"""
from types import SimpleNamespace as NS

import pytest

from core.safe_graphiti import FILTER_OK, FILTER_PARTIAL, filter_graphiti_results


def _ent(uuid, name="Name"):
    return {"uuid": uuid, "name": name}


def _edge(source, target, rel="KNOWS", fact="fact"):
    return {"source_node_uuid": source, "target_node_uuid": target,
            "relationship_type": rel, "fact": fact}


def _run(entities=(), edges=()):
    return filter_graphiti_results(NS(
        extracted_entities=list(entities), extracted_edges=list(edges)))


@pytest.mark.parametrize("first,second", [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("U1", "u1"), ("log1", "logl"), ("data_o", "data_0"),
])
def test_entity_visual_twins_dedupe_first_wins(first, second):
    result = _run([_ent(first), _ent(second)])
    assert [e["uuid"] for e in result["entities"]] == [first]
    assert result["dropped_entities"] == 1
    assert result["status"] == FILTER_PARTIAL


@pytest.mark.parametrize("first,second", [
    (_edge("l1", "t9"), _edge("I1", "t9")),
    (_edge("s9", "O0"), _edge("s9", "00")),
    (_edge("s9", "t9", "ace"), _edge("s9", "t9", "асе")),
    (_edge("s9", "t9", "loves"), _edge("s9", "t9", "Ioves")),
])
def test_edge_visual_twins_dedupe_first_wins(first, second):
    result = _run(edges=[first, second])
    assert len(result["edges"]) == 1
    assert result["edges"][0]["source_node_uuid"] == first["source_node_uuid"]
    assert result["dropped_edges"] == 1
    assert result["status"] == FILTER_PARTIAL


def test_distinct_lookalikes_stay_distinct():
    # S/5, Z/2, B/8 are not folded (same judgement as Observer).
    result = _run([_ent("s5"), _ent("z2"), _ent("b8"), _ent("rn1"), _ent("m1")])
    assert len(result["entities"]) == 5
    assert result["status"] == FILTER_OK


def test_singleton_twin_shaped_id_stays_valid():
    result = _run([_ent("l1")], [_edge("O0", "t9")])
    assert [e["uuid"] for e in result["entities"]] == ["l1"]
    assert len(result["edges"]) == 1
    assert result["status"] == FILTER_OK


def test_twin_edge_with_different_fact_is_not_merged():
    result = _run(edges=[_edge("l1", "t9", fact="one"),
                         _edge("I1", "t9", fact="two")])
    assert len(result["edges"]) == 2
