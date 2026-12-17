"""CS/CU/CV/CW hardening: chat_persistence, knowledge retrieval, erasure dry-run.

Fake driver only: these pin input/record validation and fail-closed
behaviour, not live Neo4j semantics (integration stays skipped without Docker).
"""
import asyncio
import math

import pytest

from core import chat_persistence as cp
from core import erasure_dry_run as ed
from knowledge import retrieval as kr


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def run(coro):
    return asyncio.run(coro)


# --- CS: chat persistence identity and counters ---------------------------

def test_allocate_rejects_bool_turn_and_garbage_identity():
    with pytest.raises(RuntimeError):
        run(cp.allocate_turn_index(_G([{"turn_index": True}]), "u", "c"))
    for bad in (["u"], "", "u\nforged", 123, None):
        g = _G([{"turn_index": 1}])
        with pytest.raises(ValueError):
            run(cp.allocate_turn_index(g, bad, "c"))
        assert g.driver.calls == []  # rejected before any write


def test_turn_count_rejects_corrupt_cells():
    for bad in (-3, "7", None, True, 1.5):
        with pytest.raises(RuntimeError):
            run(cp.get_conversation_turn_count(_G([{"turn_count": bad}]), "u", "c"))
    assert run(cp.get_conversation_turn_count(_G([{"turn_count": 7}]), "u", "c")) == 7
    # count() always returns one row: zero rows is unreadable, not a
    # proven-empty conversation (false zero, aligned 2026-12-15).
    with pytest.raises(RuntimeError):
        run(cp.get_conversation_turn_count(_G([]), "u", "c"))


def test_window_rejects_hanging_and_nonsense_parameters():
    base = dict(user_id="u", conversation_id="c", end_turn_index=5, window_size=2)
    for override in ({"wait_timeout": math.inf}, {"wait_timeout": math.nan},
                     {"poll_interval": math.nan}, {"poll_interval": 0},
                     {"window_size": 0}, {"window_size": -5}, {"window_size": True},
                     {"end_turn_index": True}, {"end_turn_index": 0},
                     {"expected_revision": "3"}, {"expected_revision": -1}):
        with pytest.raises(ValueError):
            run(cp.fetch_persisted_turn_window(_G([]), **{**base, **override}))


def test_window_drops_malformed_rows_and_returns_exact_window():
    rows = [{"uuid": "a", "content": "x", "turn_index": 1},
            {"uuid": "b", "content": "y", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(rows), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    assert [t["uuid"] for t in turns] == ["a", "b"]
    bad = [{"uuid": "a", "content": 123, "turn_index": 1},
           {"uuid": None, "content": "y", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(bad), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    assert turns == []  # incomplete, never certified as exact


def test_mark_summarized_rejects_string_and_garbage():
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(_G([{"updated": 1}]), turn_uuids="abc", summary_uuid="s"))
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(_G([{"updated": 1}]), turn_uuids=["a", 123], summary_uuid="s"))
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(_G([{"updated": 1}]), turn_uuids=["a"], summary_uuid=""))
    with pytest.raises(RuntimeError):
        run(cp.mark_turns_summarized(_G([{"updated": -1}]), turn_uuids=["a"], summary_uuid="s"))
    with pytest.raises(RuntimeError):  # more updated than requested
        run(cp.mark_turns_summarized(_G([{"updated": 5}]), turn_uuids=["a"], summary_uuid="s"))
    g = _G([{"updated": 1}])
    assert run(cp.mark_turns_summarized(g, turn_uuids=["a", "a"], summary_uuid="s")) == 1
    assert g.driver.calls[0][1]["turn_uuids"] == ["a"]  # deduped


def _turn_metadata(**over):
    meta = {"episode_kind": "chat_turn", "conversation_id": "c", "turn_index": 1,
            "is_correction": False, "summarized": False, "recall_derived": False,
            "recall_context_sha256": None, "recall_query_sha256": "b" * 64,
            "recall_source_ids": [], "recall_guard_authoritative": False}
    meta.update(over)
    return meta


def test_finalize_rejects_garbage_field_values_before_write():
    for over in ({"is_correction": "yes"}, {"summarized": "no"}, {"recall_derived": 123},
                 {"recall_context_sha256": "zz"}, {"recall_source_ids": "abc"},
                 {"recall_source_ids": ["a", "a"]}, {"conversation_id": ["c"]}):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(g, episode_uuid="e1", user_id="u", group_id="g",
                                         expected_state=(0, False), metadata=_turn_metadata(**over)))
        assert g.driver.calls == []
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(_G([]), episode_uuid="e1", user_id="u", group_id="g",
                                     expected_state="ab", metadata=_turn_metadata()))
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(_G([]), episode_uuid="e1", user_id="u", group_id="g",
                                     expected_state=(0, False), metadata=["x"]))


def test_finalize_summary_covers_and_provenance_validated():
    sources = [f"s{i}" for i in range(10)]
    meta = {"episode_kind": "chat_summary", "conversation_id": "c", "covers_turns": "1-10",
            "summarized_turns": sources, "derived_source_ids": sources,
            "provenance_id": "p1", "provenance_activity": "chat_summary_synthesis",
            "provenance_agent": "fractal:summary", "payload_sha256": "a" * 64}
    for over in ({"covers_turns": "1-9"}, {"covers_turns": "soon"}, {"provenance_id": ""},
                 {"payload_sha256": "zz"}, {"provenance_agent": ["x"]}):
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(_G([]), episode_uuid="e1", user_id="u", group_id="g",
                                         expected_state=(0, False), metadata={**meta, **over}))


# --- CT/CV: knowledge retrieval -------------------------------------------

def test_search_rejects_garbage_query_limit_group():
    with pytest.raises(TypeError):
        run(kr.search_knowledge(_G([]), 123))
    for bad_limit in ("10", math.nan, math.inf, True, 2.5):
        with pytest.raises(TypeError):
            run(kr.search_knowledge(_G([]), "hello", limit=bad_limit))
    with pytest.raises(ValueError):
        run(kr.search_knowledge(_G([]), "hello", group_id=["g"]))
    assert run(kr.search_knowledge(_G([]), None)) == []
    assert run(kr.search_knowledge(_G([]), "  \x00 ")) == []


def test_search_drops_malformed_and_duplicate_records():
    rows = [
        {"kind": "Entity", "uuid": None, "group_id": "g", "name": "N",
         "summary": None, "content": None, "score": math.nan},
        {"kind": "Weird", "uuid": "u2", "group_id": "g", "name": "W",
         "summary": "s", "content": None, "score": 1.0},
        {"kind": "Episodic", "uuid": "u1", "group_id": 123, "name": None,
         "summary": "  text  ", "content": None, "score": math.inf},
        {"kind": "Episodic", "uuid": "u1", "group_id": "g", "name": None,
         "summary": "dup", "content": None, "score": 0.5},
        {"kind": "Entity", "uuid": "e1", "group_id": "g", "name": "Name",
         "summary": 42, "content": "real content", "score": 0.9},
    ]
    items = run(kr.search_knowledge(_G(rows), "hello"))
    # u1 appears under two group identities (dirty 123 and "g"): an
    # identity conflict silences both copies, row order decides nothing.
    assert [(i["kind"], i["uuid"]) for i in items] == [("Entity", "e1")]
    assert items[0]["text"] == "real content" and items[0]["score"] == 0.9
    assert all(i["authoritative"] is False for i in items)


# --- CU/CW: erasure dry-run ------------------------------------------------

def test_dry_run_rejects_garbage_limit_and_details():
    for bad in (-1, "5", True, 2.5, math.nan, 10001):
        with pytest.raises(ValueError):
            run(ed.dry_run(_G([]), details=True, limit=bad))
    with pytest.raises(TypeError):
        run(ed.dry_run(_G([]), details="yes"))
    with pytest.raises(ValueError):
        ed._details([], [], [], [], -1)


def test_dry_run_empty_graph_is_read_only_report():
    report = run(ed.dry_run(_G([]), details=True, limit=5))
    assert report["read_only"] is True
    assert report["flagged_episodes"] == 0
    assert report["groups_seen"] == []
    assert report["details"]["LEGACY_FLAG_NOT_MIGRATED"] == {"objects": [], "truncated": False}


def test_dry_run_count_and_group_helpers_tolerate_corrupt_cells():
    assert ed._count(3) == 3
    for bad in (-1, "3", None, True, math.nan):
        assert ed._count(bad) == 0
    assert ed._groups(["b", None, 123, "a", "b", ""]) == ["a", "b"]
