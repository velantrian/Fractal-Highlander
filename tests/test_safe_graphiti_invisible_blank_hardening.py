"""Invisible/blank twins in safe_graphiti identities, names and text.

Before the fix, braille-blank / object-replacement / private-use (Co) /
noncharacter (Cn) suffixes passed _clean_str, so "u1"+U+2800 was
delivered beside honest "u1" as a second entity (status OK,
dropped=0), and an invisible-only uuid/name was attested as real.
"""
from types import SimpleNamespace as NS

import pytest

from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity

BLANKS = ["\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5",
          "\u2800", "\u3164", "\uffa0", "\ufffc", "\ue000", "\ufdd0"]


@pytest.mark.parametrize("ch", BLANKS)
def test_invisible_suffix_refused_in_uuid_and_name(ch):
    assert safe_entity({"uuid": "u1" + ch, "name": "Alice"}) is None
    assert safe_entity({"uuid": "u1", "name": "Alice" + ch}) is None
    assert safe_entity({"uuid": "u1", "name": "Alice",
                        "node_type": "Person" + ch}) is None


@pytest.mark.parametrize("ch", BLANKS)
def test_invisible_suffix_refused_in_edge(ch):
    assert safe_edge({"source_node_uuid": "u1" + ch,
                      "target_node_uuid": "u2",
                      "relationship_type": "KNOWS", "fact": "f"}) is None
    assert safe_edge({"source_node_uuid": "u1", "target_node_uuid": "u2",
                      "relationship_type": "KNOWS" + ch, "fact": "f"}) is None


def test_invisible_only_and_combining_only_refused():
    assert safe_entity({"uuid": "\u2800", "name": "Alice"}) is None
    assert safe_entity({"uuid": "u1", "name": "\u2800\ue000"}) is None
    assert safe_entity({"uuid": "u1", "name": "\u0301"}) is None


def test_twin_not_delivered_beside_honest():
    out = filter_graphiti_results(NS(
        extracted_entities=[{"uuid": "u1", "name": "A"},
                            {"uuid": "u1\u2800", "name": "A twin"}],
        extracted_edges=[]))
    assert [e["uuid"] for e in out["entities"]] == ["u1"]
    assert out["dropped_entities"] == 1


def test_variation_selector_identifier_refused_name_kept():
    assert safe_entity({"uuid": "u1\ufe0f", "name": "Alice"}) is None
    assert safe_entity({"uuid": "u1", "name": "Alice\ufe0f"}) is not None


def test_summary_and_fact_drop_invisible():
    ent = safe_entity({"uuid": "u1", "name": "A",
                       "summary": "fact\u2800\ue000\ufdd0 end"})
    assert ent["summary"] == "fact end"
    edge = safe_edge({"source_node_uuid": "u1", "target_node_uuid": "u2",
                      "relationship_type": "KNOWS",
                      "fact": "knows\u3164 well"})
    assert edge["fact"] == "knows well"


def test_visible_names_stay_legal():
    out = safe_entity({"uuid": "u1", "name": "\U0001f451 Велан café"})
    assert out["name"] == "\U0001f451 Велан café"
    assert safe_entity({"uuid": "u1", "name": "A\u200dB"}) is not None
