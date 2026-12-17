"""Chat persistence identity/bounds hardening.

Fake driver only: pins validation and the Cypher parameter contract, not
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


def _turn_metadata(**over):
    meta = {"episode_kind": "chat_turn", "conversation_id": "c",
            "turn_index": 1, "is_correction": False, "summarized": False,
            "recall_derived": False, "recall_context_sha256": None,
            "recall_query_sha256": None, "recall_source_ids": [],
            "recall_guard_authoritative": False}
    meta.update(over)
    return meta


def _summary_metadata(**over):
    sources = [f"s{i}" for i in range(10)]
    meta = {"episode_kind": "chat_summary", "conversation_id": "c",
            "covers_turns": "11-20", "summarized_turns": sources,
            "derived_source_ids": list(sources), "provenance_id": "p1",
            "provenance_activity": "chat_summary_synthesis",
            "provenance_agent": "fractal:summary",
            "payload_sha256": "a" * 64}
    meta.update(over)
    return meta


def test_lookalike_and_whitespace_identities_refused_before_write():
    # Each renders as / pads the real identity but minted a parallel
    # counter, conversation or owner before this pass.
    for bad in (" owner", "own er", "owner\u2028", "owner\u200b",
                "owner\u202e", "own\u0435r", "\uff4fwner", "owner\t"):
        g = _G([{"turn_index": 1}])
        with pytest.raises(ValueError):
            run(cp.allocate_turn_index(g, bad, "c"))
        assert g.driver.calls == []

    class Lying(str):
        def strip(self, *a):
            return "owner"

    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, Lying("   "), "c"))
    assert g.driver.calls == []
    # Pure single-script non-Latin identity stays legitimate.
    assert run(cp.allocate_turn_index(
        _G([{"turn_index": 3}]), "владелец", "c")) == 3


def test_counter_duplicate_rows_and_unbounded_index_refused():
    # Two counter rows: picking the first could reissue a used index.
    with pytest.raises(RuntimeError):
        run(cp.allocate_turn_index(
            _G([{"turn_index": 5}, {"turn_index": 9}]), "u", "c"))
    with pytest.raises(RuntimeError):
        run(cp.allocate_turn_index(_G([{"turn_index": 10 ** 30}]), "u", "c"))
    with pytest.raises(RuntimeError):
        run(cp.get_conversation_turn_count(
            _G([{"turn_count": 1}, {"turn_count": 2}]), "u", "c"))
    with pytest.raises(RuntimeError):
        run(cp.mark_turns_summarized(
            _G([{"updated": 1}, {"updated": 1}]),
            turn_uuids=["t1"], summary_uuid="s"))


def test_window_drops_oversized_and_hostile_rows_not_whole_poll():
    class Hostile:
        def get(self, key, default=None):
            raise RuntimeError("secret-row-message")

    rows = [Hostile(),
            {"uuid": "big", "content": "x" * (cp.MAX_TURN_CONTENT_CHARS + 1),
             "turn_index": 1},
            {"uuid": "b", "content": "y", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(rows), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    # Honestly incomplete: the oversized/hostile turn 1 is not certified
    # as a summary source, and its error message never leaks.
    assert turns == [{"uuid": "b", "content": "y", "turn_index": 2}]


def test_window_scan_is_bounded_per_poll():
    scanned = []

    def endless():
        while True:
            scanned.append(1)
            yield {"uuid": "x", "content": "y", "turn_index": 99}

    turns = run(cp.fetch_persisted_turn_window(
        _G(endless()), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    assert turns == []
    # Cap + one overflow-probe row: unscanned rows could hide a
    # conflicting duplicate, so overflow certifies nothing (2026-12-15).
    assert len(scanned) == cp.MAX_WINDOW_ROWS_SCANNED + 1


def test_finalize_hostile_dict_cannot_forge_episode_kind():
    class HostileDict(dict):
        def get(self, key, default=None):
            if key == "episode_kind":
                return "chat_turn"
            return super().get(key, default)

    meta = HostileDict(_turn_metadata(episode_kind="evil"))
    g = _G([{"uuid": "e1"}])
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(
            g, episode_uuid="e1", user_id="u", group_id="g",
            expected_state=(0, False), metadata=meta))
    assert g.driver.calls == []


def test_finalize_validates_exactly_what_it_writes():
    # Mutating the caller's dict/list during the constraint await must not
    # change the certified metadata.
    meta = _summary_metadata()
    g = _G([{"uuid": "e1"}])
    original = cp.ensure_erasure_constraints

    async def mutating(graphiti):
        meta["episode_kind"] = "evil"
        meta["summarized_turns"][0] = "evil"
        meta["payload_sha256"] = "zz"

    cp.ensure_erasure_constraints = mutating
    try:
        run(cp.finalize_chat_episode(
            g, episode_uuid="e1", user_id="u", group_id="g",
            expected_state=(0, False), metadata=meta))
    finally:
        cp.ensure_erasure_constraints = original
    sent = g.driver.calls[-1][1]
    assert sent["metadata"]["episode_kind"] == "chat_summary"
    assert sent["metadata"]["summarized_turns"][0] == "s0"
    assert sent["metadata"]["payload_sha256"] == "a" * 64
    assert sent["sources"][0] == "s0"


def test_hash_and_covers_trailing_newline_refused():
    # "$" matches before a final newline: these certified before.
    for meta in (_summary_metadata(payload_sha256="a" * 64 + "\n"),
                 _summary_metadata(covers_turns="11-20\n"),
                 _turn_metadata(recall_context_sha256="b" * 64 + "\n")):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(
                g, episode_uuid="e1", user_id="u", group_id="g",
                expected_state=(0, False), metadata=meta))
        assert g.driver.calls == []


def test_finalize_rejects_list_subclasses_and_huge_indices():
    class EqList(list):
        def __eq__(self, other):
            return True

    for meta, state in (
            (_summary_metadata(derived_source_ids=EqList(["evil"])), (0, False)),
            (_turn_metadata(recall_source_ids=EqList(["a"])), (0, False)),
            (_turn_metadata(turn_index=10 ** 30), (0, False)),
            (_turn_metadata(), (10 ** 30, False))):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(
                g, episode_uuid="e1", user_id="u", group_id="g",
                expected_state=state, metadata=meta))
        assert g.driver.calls == []
