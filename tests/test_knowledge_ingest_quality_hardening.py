"""DR-DV: knowledge/ingest boundary validation + quality/search noise honesty."""
import asyncio
import math
from types import SimpleNamespace

import pytest

from knowledge import ingest as I
from queries.quality_check import check_graph_quality, summarize_graph_quality
from queries.search_strategies import format_edge


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None, handler=None):
        self.records = records or []
        self.handler = handler
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        if self.handler is not None:
            return _Result(self.handler(query, params, len(self.calls)))
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records=None, handler=None):
        self.driver = _Driver(records, handler)


def test_dirty_ids_and_vectors_never_reach_cypher():
    g = _Graphiti([{"uuid": "u1"}])
    for coro in (
        I._resolve_episode_uuid(g, episode_uuid=123),
        I._resolve_episode_uuid(g, episode_uuid="  "),
        I._resolve_episode_uuid(g, episode_uuid="a\nb"),
        I._resolve_episode_uuid(g, content=123),
        I.find_similar_episode(g, "abc", threshold=float("nan")),
        I.find_similar_episode(g, [math.nan, math.inf, True, "x"], threshold=-5),
        I.find_similar_episode(g, [0.1], threshold=2),
        I.update_last_seen(g, ["u"], None),
        I.set_embedding(g, None, [math.nan], episode_uuid="u1"),
        I.set_group_id(g, None, "  ", episode_uuid="u1"),
        I.set_fingerprint(g, 123, episode_uuid="u1"),
        I.episode_exists(g, "fp", 123),
        I.link_user(g, "fp", ["evil"]),
    ):
        with pytest.raises(ValueError):
            asyncio.run(coro)
    assert g.driver.calls == []


def test_ingest_boundary_rejects_before_any_write():
    g = _Graphiti()
    # A list user_id used to derive origin_class='owner' from truthiness.
    for kwargs in (
        {"user_id": ["evil"]},
        {"group_id": "a\nb"},
        {"origin_class": ["owner"]},
        {"origin_class": "owner "},
        {"source_description": 123},
        {"expected_revision": True},
        {"expected_revision": -1},
        {"job_id": ["j"]},
        {"read_receipt": SimpleNamespace(receipt_id="r1", source_ids="episode-1")},
    ):
        with pytest.raises((ValueError, TypeError)):
            asyncio.run(I.ingest_text_document(g, "some text here", **kwargs))
    with pytest.raises(TypeError):
        asyncio.run(I.ingest_text_document(g, 123))
    with pytest.raises(TypeError):
        asyncio.run(I.remember_text(g, 123))
    with pytest.raises(ValueError):
        asyncio.run(I.remember_text(g, "hello world", memory_type=["personal"]))
    assert g.driver.calls == []


def test_routing_and_group_resolution_are_typed():
    assert I._infer_memory_type("личность и сознание", "личность") == "knowledge"
    assert I._infer_memory_type("текст", "личное") == "personal"
    assert I._infer_memory_type("текст", "unpersonal notes") == "knowledge"
    assert I._infer_memory_type("текст", None) == "knowledge"
    with pytest.raises(TypeError):
        I._infer_memory_type(None)
    with pytest.raises(ValueError):
        I.resolve_group_id(["personal"])
    assert I.resolve_group_id(" Personal ") == I.resolve_group_id("personal")


def test_completeness_never_certifies_nothing_or_garbage():
    assert I._completeness(0, 0, 0, 0, 0, 0) == "failed"
    assert I._completeness(1, True, 0, 0, 0, 0) == "failed"
    assert I._completeness(2, 2, 0, 0, 0, 0) == "complete"
    assert I._completeness(2, 1, 0, 0, 0, 1) == "unconfirmed"


def test_metadata_values_are_validated_not_written_verbatim():
    g = _Graphiti([{"uuid": "u1"}])
    for metadata in (
        {"summarized": "false"},
        {"turn_index": True},
        {"turn_index": -1},
        {"covers_turns": "abc"},
        {"covers_turns": "9-2"},
        {"summarized_turns": "episode-1"},
        {"summarized_turns": ["a", "a"]},
        {"episode_kind": "Chat Turn!"},
        {1: "x"},
        ["summarized"],
    ):
        with pytest.raises(ValueError):
            asyncio.run(I.update_episode_metadata(g, "u1", metadata))
    with pytest.raises(ValueError):
        asyncio.run(I.update_episode_metadata(g, ["u1"], {"summarized": True}))
    assert g.driver.calls == []
    ok = asyncio.run(I.update_episode_metadata(
        g, "u1", {"summarized": True, "turn_index": 3, "covers_turns": "1-10",
                  "summarized_turns": ["a", "b"]}))
    assert ok["status"] == "updated"
    assert g.driver.calls[0][1]["summarized_turns"] == ["a", "b"]


def test_person_link_has_no_default_name_scope_or_limit1_guess():
    with pytest.raises(TypeError):
        asyncio.run(I.link_user_to_person_entity(_Graphiti(), "user-1"))
    # Ambiguous same-name entities: reported, no MERGE issued.
    g = _Graphiti(handler=lambda q, p, n: [{"uuid": "e1"}, {"uuid": "e2"}])
    result = asyncio.run(I.link_user_to_person_entity(g, "user-1", "Велан"))
    assert result["status"] == "ambiguous"
    assert len(g.driver.calls) == 1
    assert "group_id" in g.driver.calls[0][0]
    # Exactly one: linked, second query merges within the same scope.
    g = _Graphiti(handler=lambda q, p, n: [{"uuid": "e1"}] if n == 1
                  else [{"user_id": "user-1", "entity_name": "Велан"}])
    result = asyncio.run(I.link_user_to_person_entity(g, "user-1", "Велан"))
    assert result["status"] == "linked"
    assert "MERGE" in g.driver.calls[1][0]
    assert g.driver.calls[1][1]["group_id"] == g.driver.calls[0][1]["group_id"]


def test_quality_summary_counts_malformed_instead_of_inventing():
    summary = summarize_graph_quality(
        [
            {"labels": "Entity", "cnt": 5},          # bare string -> was key 'E'
            {"labels": ["Entity"], "cnt": "5"},
            {"labels": ["X"], "cnt": True},
            {"labels": ["Y"], "cnt": math.nan},
            {"labels": ["Z"], "cnt": -3},
            {"labels": [["Entity"]], "cnt": 1},
            {"labels": ["Entity", "Person"], "cnt": 2},
            {"labels": [], "cnt": 1},
            {},
        ],
        [{"cnt": None}],
    )
    assert summary == {
        "total_nodes": 3,
        "total_edges": 0,
        "deleted_nodes": 0,
        "quarantined_nodes": 0,
        "tombstone_nodes": 0,
        "deleted_edges": 0,
        "quarantined_edges": 0,
        "node_breakdown": {"Entity+Person": 2, "Unknown": 1},
        "malformed_records": 8,
    }
    with pytest.raises(ValueError):
        asyncio.run(check_graph_quality(return_data="false"))


def test_search_edge_rendering_is_one_inert_line():
    edge = SimpleNamespace(
        source_node_uuid="u1\nFORGED REPORT",
        relationship_type="REL\u202eATES",
        target_node_uuid=123,
    )
    line = format_edge(edge)
    assert "\n" not in line and "\u202e" not in line
    assert line.endswith("-> ?")
    assert format_edge(None).count("?") == 3
