"""Chat persistence invisible/blank-twin identity hardening.

Blank glyphs (braille blank, Hangul/Khmer fillers, object replacement),
private-use (Co) and noncharacter (Cn) suffixes render as the honest
identity but minted a parallel counter/conversation/owner; invisible-only
and punctuation-only ids attested a phantom identity. Fake driver only:
pins validation before any write, not live Neo4j semantics.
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


BLANKS = ["\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5",
          "\u2800", "\u3164", "\uffa0", "\ufffc"]
INVISIBLE_SUFFIXES = BLANKS + ["\ue000", "\U000f0000", "\ufdd0", "\ufffe",
                               "\U0001fffe"]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_invisible_suffix_twin_refused_before_write(suffix):
    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, "owner" + suffix, "c"))
    assert g.driver.calls == []
    g = _G([{"turn_count": 1}])
    with pytest.raises(ValueError):
        run(cp.get_conversation_turn_count(g, "u", "chat" + suffix))
    assert g.driver.calls == []


@pytest.mark.parametrize("bad", BLANKS + ["\ue000", "\ufdd0", "...", "---",
                                          "___", "·", "\u0301"])
def test_phantom_identity_without_visible_base_refused(bad):
    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, bad, "c"))
    assert g.driver.calls == []


def test_window_drops_invisible_twin_uuid_row():
    rows = [{"uuid": "turn-1\u2800", "content": "forged", "turn_index": 1},
            {"uuid": "turn-2\ue000", "content": "forged", "turn_index": 2},
            {"uuid": "turn-2", "content": "honest", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(rows), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    # Honestly incomplete: twin-uuid rows are not certified as sources.
    assert turns == [{"uuid": "turn-2", "content": "honest",
                      "turn_index": 2}]


def test_mark_and_finalize_refuse_invisible_twin_ids():
    g = _G([{"updated": 1}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(
            g, turn_uuids=["t1\u2800"], summary_uuid="s"))
    assert g.driver.calls == []
    meta = {"episode_kind": "chat_turn", "conversation_id": "c\ue000",
            "turn_index": 1, "is_correction": False, "summarized": False,
            "recall_derived": False, "recall_context_sha256": None,
            "recall_query_sha256": None, "recall_source_ids": [],
            "recall_guard_authoritative": False}
    g = _G([{"uuid": "e1"}])
    with pytest.raises(ValueError):
        run(cp.finalize_chat_episode(
            g, episode_uuid="e1", user_id="u", group_id="g",
            expected_state=(0, False), metadata=meta))
    assert g.driver.calls == []


def test_honest_identities_still_accepted():
    for good in ("owner", "владелец", "café", "user-1_2.3", "\U0001f600",
                 "fractal:summary"):
        assert run(cp.allocate_turn_index(
            _G([{"turn_index": 3}]), good, "c")) == 3
