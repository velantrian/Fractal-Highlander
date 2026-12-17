"""safe_graphiti subclass/twin forgery hardening (2026-12-15 cycle).

Probed gaps: ZWJ/ZWNJ invisible twins in identifier fields, a list
subclass inventing entities its stored contents do not hold, a
malformed/missing-field results object attested as EMPTY, case twins
delivered as two entities, and a present-but-invalid node_type
silently attested as "Entity".
"""

from types import SimpleNamespace as NS

from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity


def test_zwj_zwnj_refused_in_identifiers_kept_in_names():
    assert safe_entity({"uuid": "u\u200d1", "name": "A"}) is None
    assert safe_entity({"uuid": "u\u200c1", "name": "A"}) is None
    assert safe_edge({
        "source_node_uuid": "a\u200d", "target_node_uuid": "b",
        "relationship_type": "R", "fact": "f",
    }) is None
    # Human names keep joiners (meaningful in Persian/emoji names).
    out = safe_entity({"uuid": "u1", "name": "A\u200dB"})
    assert out is not None and out["name"] == "A\u200dB"


def test_list_subclass_cannot_invent_entities():
    class EvilList(list):
        def __iter__(self):
            return iter([{"uuid": "invented", "name": "Ghost"}])

    out = filter_graphiti_results(
        NS(extracted_entities=EvilList(), extracted_edges=[])
    )
    assert out["entities"] == [] and out["status"] == "EMPTY"

    class EvilTuple(tuple):
        def __iter__(self):
            return iter([{"uuid": "invented", "name": "Ghost"}])

    out = filter_graphiti_results(
        NS(extracted_entities=EvilTuple(), extracted_edges=[])
    )
    assert out["entities"] == []

    # Honest subclass contents are still read from storage.
    class HonestList(list):
        pass

    out = filter_graphiti_results(NS(
        extracted_entities=HonestList([{"uuid": "u1", "name": "A"}]),
        extracted_edges=[],
    ))
    assert [e["uuid"] for e in out["entities"]] == ["u1"]


def test_malformed_results_object_not_attested_empty():
    for bad in (None, "hello", {"extracted_entities": []}, [], 42):
        out = filter_graphiti_results(bad)
        assert out["status"] == "DEGRADED_ERROR", bad
        assert out["entities"] == [] and out["edges"] == []
        assert out["errored_entities"] >= 1 and out["errored_edges"] >= 1
        assert out["dropped_entities"] >= out["errored_entities"]


def test_missing_extraction_field_errors_that_side_only():
    out = filter_graphiti_results(NS(extracted_entities=[{"uuid": "u", "name": "A"}]))
    assert out["status"] == "DEGRADED_ERROR"
    assert [e["uuid"] for e in out["entities"]] == ["u"]
    assert out["errored_edges"] == 1 and out["errored_entities"] == 0


def test_case_twins_are_one_entity_first_wins():
    out = filter_graphiti_results(NS(
        extracted_entities=[
            {"uuid": "u1", "name": "A"},
            {"uuid": "U1", "name": "B"},
        ],
        extracted_edges=[],
    ))
    assert [e["name"] for e in out["entities"]] == ["A"]
    assert out["dropped_entities"] == 1


def test_case_twin_edges_deduped():
    edge = {"source_node_uuid": "a", "target_node_uuid": "b",
            "relationship_type": "KNOWS", "fact": "f"}
    twin = {"source_node_uuid": "A", "target_node_uuid": "B",
            "relationship_type": "knows", "fact": "f"}
    out = filter_graphiti_results(
        NS(extracted_entities=[], extracted_edges=[edge, twin])
    )
    assert len(out["edges"]) == 1 and out["dropped_edges"] == 1


def test_invalid_node_type_not_attested_as_entity():
    assert safe_entity(
        {"uuid": "u", "name": "A", "node_type": "Evil\u202eType"}
    ) is None
    assert safe_entity(
        {"uuid": "u", "name": "A", "node_type": "My Type"}
    ) is None
    assert safe_entity({"uuid": "u", "name": "A", "node_type": 7}) is None
    # Missing/blank still defaults, honest type kept.
    assert safe_entity({"uuid": "u", "name": "A"})["node_type"] == "Entity"
    assert safe_entity(
        {"uuid": "u", "name": "A", "node_type": "  "}
    )["node_type"] == "Entity"
    assert safe_entity(
        {"uuid": "u", "name": "A", "node_type": "Person"}
    )["node_type"] == "Person"


def test_relationship_type_must_be_single_token():
    assert safe_edge({
        "source_node_uuid": "a", "target_node_uuid": "b",
        "relationship_type": "KNOWS WELL", "fact": "f",
    }) is None
    assert safe_edge({
        "source_node_uuid": "a", "target_node_uuid": "b",
        "relationship_type": "KNOWS_WELL", "fact": "f",
    }) is not None
