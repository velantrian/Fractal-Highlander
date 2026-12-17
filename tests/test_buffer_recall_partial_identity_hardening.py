"""Buffer/recall partial-stream + identity honesty (2026-12-16 pass).

Reproduced by read-only probe, then fixed at root:
- recall_telemetry._bounded_records returned rows-so-far when the
  record stream died mid-iteration: a partial read attested as a
  complete single row (duplicate identity past the death invisible).
- conversation_buffer placeholder turn_id was the window index:
  after eviction the same id named a DIFFERENT turn, so a caller
  deduplicating on it silently dropped the new turn.
- add_turn on a 1-message buffer reported success while storing
  nothing readable (user half evicted by assistant half, orphan
  dropped on read).
- get_recent_messages(max_chars=...) truncated the newest message
  with no marker, and a lone pair over budget vanished entirely
  despite the docstring promising the newest is kept.
"""
import pytest

from core.conversation_buffer import ConversationBuffer
from core.recall_telemetry import _bounded_records


class _Res:
    def __init__(self, records):
        self.records = records


def _dying(rows):
    def gen():
        yield from rows
        raise RuntimeError("stream died")
    return _Res(gen())


def test_partial_record_stream_attests_nothing():
    assert _bounded_records(_dying([{"recorded": 1}])) == []
    assert _bounded_records(_dying([])) == []


def test_clean_and_duplicate_record_streams_unchanged():
    assert _bounded_records(_Res([{"a": 1}])) == [{"a": 1}]
    # 2nd row proves duplicate identity; stream need not be drained.
    assert _bounded_records(_dying([{"a": 1}, {"a": 2}])) == [{"a": 1}, {"a": 2}]


def test_placeholder_turn_id_never_reused_for_another_turn():
    b = ConversationBuffer(max_messages=4)
    b.conversation_id = "abcd1234"
    for q in ("qA", "qB"):
        b.add_message("user", q)
        b.add_message("assistant", "a" + q[1])
    before = dict(b.get_last_n_turns(2))
    b.add_message("user", "qC")       # evicts qA
    b.add_message("assistant", "aC")  # evicts aA
    after = dict(b.get_last_n_turns(2))
    # qB keeps its identity across eviction; qC does not inherit qA's.
    qb_id = next(k for k, v in before.items() if "qB" in v)
    qa_id = next(k for k, v in before.items() if "qA" in v)
    assert "qB" in after[qb_id]
    assert qa_id not in after
    assert len(set(after)) == 2


def test_add_turn_refuses_buffer_that_cannot_hold_a_pair():
    b = ConversationBuffer(max_messages=1)
    with pytest.raises(ValueError):
        b.add_turn("question", "answer")
    assert b.get_recent_messages() == []
    # Single messages still work in a 1-message buffer.
    b.add_message("user", "only")
    assert b.get_recent_messages() == [{"role": "user", "content": "only"}]


def test_max_chars_truncation_is_marked_and_pair_survives():
    b = ConversationBuffer()
    b.add_message("user", "hello world secret tail " + "x" * 80)
    out = b.get_recent_messages(6, max_chars=40)
    assert sum(len(m["content"]) for m in out) <= 40
    assert "обрезано" in out[0]["content"]

    b2 = ConversationBuffer()
    b2.add_turn("hello world secret tail " + "x" * 80, "ok answer here " + "y" * 80)
    out2 = b2.get_recent_messages(6, max_chars=40)
    assert [m["role"] for m in out2] == ["user", "assistant"]
    assert sum(len(m["content"]) for m in out2) <= 40
    assert "обрезано" in out2[0]["content"] or "обрезано" in out2[1]["content"]
