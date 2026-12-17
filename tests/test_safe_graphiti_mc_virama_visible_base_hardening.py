"""Mc-virama / Me twins and punctuation phantoms in safe_graphiti.

Before the fix all nine Mc viramas / musical stems passed _clean_str,
so "u1" + U+A9C0 was delivered beside honest "u1" as a second entity,
"Velan" + virama was a twin person, "KNOWS" + virama a twin relation,
and the glyphs survived verbatim in summary/fact. A bare "$" (Sc)
attested a phantom uuid/name. Visible Mc vowel signs, emoji, "$100"
and Cyrillic names stay legal.
"""
from types import SimpleNamespace as NS

import pytest

from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_refused_in_uuid_name_and_node_type(ch):
    assert safe_entity({"uuid": "u1" + ch, "name": "Velan"}) is None
    assert safe_entity({"uuid": "u1", "name": "Velan" + ch}) is None
    assert safe_entity({"uuid": "u1", "name": "Velan",
                        "node_type": "Person" + ch}) is None


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_refused_in_edge(ch):
    assert safe_edge({"source_node_uuid": "u1" + ch,
                      "target_node_uuid": "u2",
                      "relationship_type": "KNOWS", "fact": "f"}) is None
    assert safe_edge({"source_node_uuid": "u1", "target_node_uuid": "u2",
                      "relationship_type": "KNOWS" + ch, "fact": "f"}) is None


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_dropped_from_summary_and_fact(ch):
    ent = safe_entity({"uuid": "u1", "name": "Velan",
                       "summary": "fact" + ch + " end"})
    assert ent["summary"] == "fact end"
    edge = safe_edge({"source_node_uuid": "u1", "target_node_uuid": "u2",
                      "relationship_type": "KNOWS",
                      "fact": "knows" + ch + " well"})
    assert edge["fact"] == "knows well"


def test_virama_twin_not_delivered_beside_honest():
    out = filter_graphiti_results(NS(
        extracted_entities=[{"uuid": "u1", "name": "A"},
                            {"uuid": "u1\ua9c0", "name": "A twin"}],
        extracted_edges=[]))
    assert [e["uuid"] for e in out["entities"]] == ["u1"]
    assert out["dropped_entities"] == 1


def test_enclosing_me_mark_refused_and_dropped_from_text():
    assert safe_entity({"uuid": "u1", "name": "Velan\u20e3"}) is None
    assert safe_entity({"uuid": "u1\u20d0", "name": "Velan"}) is None
    ent = safe_entity({"uuid": "u1", "name": "Velan",
                       "summary": "a\u20e3b"})
    assert ent["summary"] == "ab"


def test_bare_symbol_phantom_refused():
    assert safe_entity({"uuid": "$", "name": "Velan"}) is None
    assert safe_entity({"uuid": "u1", "name": "$"}) is None
    assert safe_entity({"uuid": "u1", "name": "..."}) is None


def test_visible_names_stay_legal():
    assert safe_entity({"uuid": "u1", "name": "Велан café"}) is not None
    assert safe_entity({"uuid": "u1", "name": "क\u093e"}) is not None
    assert safe_entity({"uuid": "u1", "name": "☀️"}) is not None
    assert safe_entity({"uuid": "u1", "name": "$100"}) is not None
    ent = safe_entity({"uuid": "u1", "name": "Velan",
                       "summary": "क\u093e ☀️ $100"})
    assert ent["summary"] == "क\u093e ☀️ $100"
