"""Distinct turns must never share (or twin) one dedupe identity.

add_message refuses a reused/twin turn_id, but a mutated buffer read
through get_last_n_turns handed two different turns the same
placeholder (duplicate seq, duplicate turn_id, twin turn_ids, or the
content-hash fallback for identical turns). A caller deduplicating
on that id drops real history. Tiny max_chars budgets also attested
an empty user half beside a silently truncated assistant half.
"""
from collections import deque

from core.conversation_buffer import ConversationBuffer, _identity_key


def _buf(entries):
    b = ConversationBuffer(max_messages=12)
    b.buffer = deque(entries, maxlen=12)
    return b


def _turn(user, assistant, seq_u, seq_a, turn_id=None):
    return [
        {"role": "user", "content": user, "seq": seq_u, "turn_id": turn_id},
        {"role": "assistant", "content": assistant, "seq": seq_a,
         "turn_id": turn_id},
    ]


def _assert_distinct_ids(turns):
    assert len(turns) == 2
    ids = [t[0] for t in turns]
    assert len(set(ids)) == 2
    assert len({_identity_key(i) for i in ids}) == 2


def test_duplicate_seq_distinct_turns_get_distinct_ids():
    b = _buf(_turn("first question", "first answer", 7, 8)
             + _turn("second question", "second answer", 7, 9))
    turns = b.get_last_n_turns(2)
    _assert_distinct_ids(turns)
    assert "first" in turns[0][1] and "second" in turns[1][1]
    # Stable across repeated reads of the same window.
    assert b.get_last_n_turns(2) == turns


def test_duplicate_turn_id_distinct_turns_get_distinct_ids():
    b = _buf(_turn("first question", "first answer", 1, 2, "turn-1")
             + _turn("second question", "second answer", 3, 4, "turn-1"))
    _assert_distinct_ids(b.get_last_n_turns(2))


def test_twin_turn_ids_distinct_turns_get_distinct_ids():
    b = _buf(_turn("first question", "first answer", 1, 2, "l1")
             + _turn("second question", "second answer", 3, 4, "I1"))
    _assert_distinct_ids(b.get_last_n_turns(2))


def test_identical_turns_without_seq_get_distinct_ids():
    entries = _turn("yes please", "done now", None, None) \
        + _turn("yes please", "done now", None, None)
    for e in entries:
        del e["seq"]
    _assert_distinct_ids(_buf(entries).get_last_n_turns(2))


def test_honest_turn_ids_unchanged():
    b = ConversationBuffer()
    b.add_turn("q1 text", "a1 text")
    b.add_turn("q2 text", "a2 text")
    turns = b.get_last_n_turns(2)
    assert len({t[0] for t in turns}) == 2
    assert all(":h" not in t[0] and "#" not in t[0] for t in turns)


def test_tiny_max_chars_never_empty_or_silent_half():
    b = ConversationBuffer()
    b.add_turn("hello world question", "hello world answer")
    assert b.get_recent_messages(6, max_chars=1) == []
    for mc in (2, 3, 4):
        msgs = b.get_recent_messages(6, max_chars=mc)
        assert sum(len(m["content"]) for m in msgs) <= mc
        assert all(m["content"] for m in msgs)
        # Truncation stays visible in every truncated half.
        assert all(m["content"].endswith("…") for m in msgs)


def test_single_message_tiny_budget_shows_truncation():
    b = ConversationBuffer()
    b.add_message("user", "hello world question")
    assert b.get_recent_messages(6, max_chars=1) == [
        {"role": "user", "content": "…"}]
