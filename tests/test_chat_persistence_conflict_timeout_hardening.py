"""Chat persistence conflict/timeout hardening (2026-12-15).

NFKC-twin identities, false-zero counts, first-row-wins window
conflicts, hung drivers, born-summarized turns and self-contradicting
recall provenance. Fake driver only: pins the Python contract, not
live database semantics. Databases are replaceable tools; the
contract under test is memory/provenance honesty.
"""
import asyncio
import time

import pytest

from core import chat_persistence as cp


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None, hang=False, fail=False):
        self.records = records or []
        self.calls = []
        self.hang = hang
        self.fail = fail

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        if self.hang:
            await asyncio.sleep(3600)
        if self.fail:
            raise RuntimeError("forged driver detail: secret-host")
        return _Res(self.records)


class _G:
    def __init__(self, records=None, **kw):
        self.driver = _Driver(records, **kw)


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


def _window(rows, **over):
    kw = dict(user_id="u", conversation_id="c", end_turn_index=1,
              window_size=1, wait_timeout=0)
    kw.update(over)
    return run(cp.fetch_persisted_turn_window(_G(rows), **kw))


def test_nfkc_twin_identities_refused_before_write():
    # Decomposed/compatibility spellings render as the composed
    # identity but minted a parallel counter/conversation.
    for twin in ("cafe\u0301", "\u212bser", "\u212aevin", "\u1100\u1161"):
        g = _G([{"turn_index": 1}])
        with pytest.raises(ValueError):
            run(cp.allocate_turn_index(g, twin, "c"))
        assert g.driver.calls == []
    # Honest composed forms still work.
    assert run(cp.allocate_turn_index(
        _G([{"turn_index": 1}]), "caf\u00e9", "\uac00")) == 1


def test_empty_count_rows_are_not_false_zero():
    with pytest.raises(RuntimeError):
        run(cp.get_conversation_turn_count(_G([]), "u", "c"))
    with pytest.raises(RuntimeError):
        run(cp.mark_turns_summarized(
            _G([]), turn_uuids=["t1"], summary_uuid="s1"))
    assert run(cp.get_conversation_turn_count(
        _G([{"turn_count": 0}]), "u", "c")) == 0


def test_window_conflicting_duplicate_poisons_index_not_first_wins():
    forged = {"uuid": "forged", "content": "FORGED", "turn_index": 1}
    real = {"uuid": "real", "content": "REAL", "turn_index": 1}
    assert _window([forged, real]) == []
    assert _window([real, forged]) == []
    # Same uuid, different body: still a conflict, not first-wins.
    assert _window([{"uuid": "t1", "content": "FORGED", "turn_index": 1},
                    {"uuid": "t1", "content": "REAL", "turn_index": 1}]) == []
    # Exact duplicate rows are one honest turn.
    assert _window([real, dict(real)]) == [
        {"uuid": "real", "content": "REAL", "turn_index": 1}]


def test_window_conflict_after_filling_row_still_poisons():
    rows = [{"uuid": "t1", "content": "one", "turn_index": 1},
            {"uuid": "t2", "content": "two", "turn_index": 2},
            {"uuid": "evil", "content": "FORGED", "turn_index": 1}]
    turns = _window(rows, end_turn_index=2, window_size=2)
    assert [t["turn_index"] for t in turns] == [2]


def test_window_uuid_reused_at_another_index_poisons_both():
    rows = [{"uuid": "t1", "content": "one", "turn_index": 1},
            {"uuid": "t1", "content": "one", "turn_index": 2}]
    assert _window(rows, end_turn_index=2, window_size=2) == []


def test_window_scan_overflow_certifies_nothing():
    row = {"uuid": "t1", "content": "one", "turn_index": 1}
    rows = [dict(row) for _ in range(cp.MAX_WINDOW_ROWS_SCANNED + 1)]
    assert _window(rows) == []


def test_hung_driver_times_out_cleanly(monkeypatch):
    monkeypatch.setattr(cp, "QUERY_TIMEOUT_SECONDS", 0.2)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="graph query failed"):
        run(cp.allocate_turn_index(_G(hang=True), "u", "c"))
    assert time.monotonic() - started < 5
    # Window poll: hung driver is an incomplete window at the deadline,
    # not a hang past it and not a certified empty summary source.
    started = time.monotonic()
    assert _window([], ) == []  # sanity: instant driver, no rows
    turns = run(cp.fetch_persisted_turn_window(
        _G(hang=True), user_id="u", conversation_id="c",
        end_turn_index=1, window_size=1, wait_timeout=0.3,
        poll_interval=0.05))
    assert turns == []
    assert time.monotonic() - started < 5


def test_driver_error_message_not_leaked():
    with pytest.raises(RuntimeError) as excinfo:
        run(cp.get_conversation_turn_count(_G(fail=True), "u", "c"))
    assert "secret-host" not in str(excinfo.value)


def test_turn_cannot_be_born_summarized():
    g = _G([{"uuid": "e1"}])
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(
            g, episode_uuid="e1", user_id="u", group_id="g",
            expected_state=(0, False),
            metadata=_turn_metadata(summarized=True)))
    assert g.driver.calls == []


def test_recall_provenance_must_not_contradict_itself():
    for over in ({"recall_source_ids": ["x"]},
                 {"recall_context_sha256": "a" * 64}):
        g = _G([{"uuid": "e1"}])
        with pytest.raises(ValueError):
            run(cp.finalize_chat_episode(
                g, episode_uuid="e1", user_id="u", group_id="g",
                expected_state=(0, False),
                metadata=_turn_metadata(**over)))
        assert g.driver.calls == []
    # Honest shapes still finalize: query hash alone without
    # derivation, and derived with sources/context hash.
    for meta in (_turn_metadata(recall_query_sha256="b" * 64),
                 _turn_metadata(recall_derived=True,
                                recall_source_ids=["x"],
                                recall_context_sha256="a" * 64)):
        run(cp.finalize_chat_episode(
            _G([{"uuid": "e1"}]), episode_uuid="e1", user_id="u",
            group_id="g", expected_state=(0, False), metadata=meta))
