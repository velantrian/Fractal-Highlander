"""Summary-binding hardening: chat_persistence provenance must be exact.

Fake driver only: these pin the Cypher contract and input validation, not
live Neo4j semantics (integration stays skipped without Docker).
"""
import asyncio

import pytest

from core import chat_persistence as cp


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


def _summary_metadata(**over):
    sources = [f"s{i}" for i in range(10)]
    meta = {"episode_kind": "chat_summary", "conversation_id": "c",
            "covers_turns": "11-20", "summarized_turns": sources,
            "derived_source_ids": sources, "provenance_id": "p1",
            "provenance_activity": "chat_summary_synthesis",
            "provenance_agent": "fractal:summary",
            "payload_sha256": "a" * 64}
    meta.update(over)
    return meta


def test_mark_summarized_binds_to_real_visible_summary_and_owner():
    g = _G([{"updated": 1}])
    assert run(cp.mark_turns_summarized(
        g, turn_uuids=["t1"], summary_uuid="sum1")) == 1
    cypher, kw = g.driver.calls[0]
    # The summary must exist, be finalized/visible, own the turn via
    # summarized_turns, and share conversation/group/user with it.
    for fragment in ("chat_summary", "chat_finalized=true", "STORED_FOR",
                     "summarized_turns", "conversation_id=s.conversation_id",
                     "group_id=s.group_id", "FractalErasure"):
        assert fragment in cypher, fragment
    assert kw == {"turn_uuids": ["t1"], "summary_uuid": "sum1"}


def test_finalize_summary_requires_payload_hash_and_bounded_covers():
    for over in ({"payload_sha256": None},
                 {"covers_turns": "9" * 5000 + "-10"},
                 {"covers_turns": "11-21"},
                 {"summarized_turns": ["x" * 600] + [f"s{i}" for i in range(9)],
                  "derived_source_ids": ["x" * 600] + [f"s{i}" for i in range(9)]},
                 {"summarized_turns": [["nested"]] + [f"s{i}" for i in range(9)],
                  "derived_source_ids": [["nested"]] + [f"s{i}" for i in range(9)]}):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(
                g, episode_uuid="e1", user_id="u", group_id="g",
                expected_state=(0, False), metadata=_summary_metadata(**over)))
        assert g.driver.calls == []  # refused before any write


def test_finalize_summary_sources_must_be_exactly_the_covered_turns():
    g = _G([{"uuid": "e1"}])
    run(cp.finalize_chat_episode(
        g, episode_uuid="e1", user_id="u", group_id="g",
        expected_state=(0, False), metadata=_summary_metadata()))
    cypher, kw = g.driver.calls[-1]
    assert kw["covers_start"] == 11
    assert "n.turn_index=$covers_start+i" in cypher
    assert "n.uuid=$sources[i]" in cypher


def test_finalize_turn_passes_no_covers_start():
    meta = {"episode_kind": "chat_turn", "conversation_id": "c",
            "turn_index": 1, "is_correction": False, "summarized": False,
            "recall_derived": False, "recall_context_sha256": None,
            "recall_query_sha256": None, "recall_source_ids": [],
            "recall_guard_authoritative": False}
    g = _G([{"uuid": "e1"}])
    run(cp.finalize_chat_episode(
        g, episode_uuid="e1", user_id="u", group_id="g",
        expected_state=(0, False), metadata=meta))
    assert g.driver.calls[-1][1]["covers_start"] is None
    for bad_ids in (["x" * 600], [["nested"]], ["a\nforged"]):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(
                g, episode_uuid="e1", user_id="u", group_id="g",
                expected_state=(0, False),
                metadata={**meta, "recall_source_ids": bad_ids}))
        assert g.driver.calls == []


def test_window_drops_duplicates_and_out_of_range_rows():
    rows = [{"uuid": "a", "content": "x", "turn_index": 99},
            {"uuid": "a", "content": "x", "turn_index": 99},
            {"uuid": "b", "content": "y", "turn_index": 2},
            {"uuid": "b2", "content": "z", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(rows), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    # Incomplete window is honest, never a full-sized duplicate/
    # out-of-range imitation. The conflicting duplicate at index 2
    # poisons that index instead of first-row-wins (2026-12-15): tie
    # order is arbitrary, so neither "b" nor "b2" may be certified.
    assert turns == []
