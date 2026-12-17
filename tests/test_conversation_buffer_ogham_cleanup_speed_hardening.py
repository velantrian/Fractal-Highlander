"""Ogham-space twin id, cleanup bounds, mutated stamp, linear window.

U+1680 (Zs, NFKC-stable) minted a parallel buffer partition beside
the space spelling; cleanup_inactive_buffers(10**400) crashed in
math.isfinite; a mutated naive _last_cleanup crashed every boundary
call and a future one disabled idle cleanup forever; the max_chars
window re-summed and pop(0)-ed per dropped message (O(n^2), ~1.5 s
on a full 10k buffer). 2026-12-16.
"""
import time
from datetime import datetime, timedelta, timezone

import pytest

import core.conversation_buffer as cb
from core.conversation_buffer import ConversationBuffer


@pytest.mark.parametrize("dirty", [
    "velan\u1680smith", "velan \u1680smith", "velan\u1680 smith",
])
def test_ogham_space_id_refused(dirty):
    assert cb._clean_id(dirty) is None
    assert cb.clear_user_buffer(dirty) == 0


@pytest.mark.parametrize("dirty", ["\u1680velan", "velan\u1680"])
def test_edge_ogham_space_not_a_clean_id(dirty):
    # strip() removes the edge glyph, so _is_clean_id (the boundary
    # check) refuses the padded spelling like a padded space id.
    assert not cb._is_clean_id(dirty)
    assert cb.clear_user_buffer(dirty) == 0


def test_honest_ids_still_clean():
    assert cb._clean_id("velan smith") == "velan smith"
    assert cb._clean_id("велан") == "велан"


def test_cleanup_huge_int_bound_keeps_everything():
    assert cb.cleanup_inactive_buffers(10**400) == 0
    assert cb.cleanup_inactive_buffers(24) >= 0
    with pytest.raises(ValueError):
        cb.cleanup_inactive_buffers(float("nan"))
    with pytest.raises(ValueError):
        cb.cleanup_inactive_buffers(-1)
    with pytest.raises(ValueError):
        cb.cleanup_inactive_buffers(True)


def test_mutated_cleanup_stamp_revalidated(monkeypatch):
    monkeypatch.setattr(cb, "_last_cleanup", datetime(2026, 1, 1))
    cb._maybe_cleanup()  # naive stamp: sweep, no crash
    assert cb._last_cleanup.tzinfo is not None
    future = datetime.now(timezone.utc) + timedelta(days=3650)
    monkeypatch.setattr(cb, "_last_cleanup", future)
    cb._maybe_cleanup()  # future stamp must not disable cleanup
    assert cb._last_cleanup < future
    recent = datetime.now(timezone.utc)
    monkeypatch.setattr(cb, "_last_cleanup", recent)
    cb._maybe_cleanup()  # honest recent stamp still skips the sweep
    assert cb._last_cleanup is recent


def _buffer(pairs, size=100):
    buf = ConversationBuffer(max_messages=10000)
    for i in range(pairs):
        buf.add_message("user", f"question {i} " + "x" * size)
        buf.add_message("assistant", f"answer {i} " + "y" * size)
    return buf


def test_max_chars_window_semantics_kept():
    buf = _buffer(10)
    kept = buf.get_recent_messages(limit=20, max_chars=500)
    assert kept and kept[0]["role"] == "user"
    assert sum(len(m["content"]) for m in kept) <= 500
    assert "question 9" in kept[-2]["content"]
    # Lone pair over budget: both halves truncated, neither vanishes.
    pair = _buffer(1, size=400).get_recent_messages(limit=2, max_chars=100)
    assert [m["role"] for m in pair] == ["user", "assistant"]
    assert sum(len(m["content"]) for m in pair) <= 100
    # Orphan assistant at the head still drops.
    buf2 = ConversationBuffer(max_messages=10)
    buf2.add_message("assistant", "orphan answer")
    buf2.add_message("user", "real question")
    assert [m["role"] for m in buf2.get_recent_messages(limit=10)] == ["user"]


def test_max_chars_window_is_linear():
    buf = _buffer(5000)
    start = time.time()
    kept = buf.get_recent_messages(limit=10000, max_chars=500)
    assert time.time() - start < 0.5
    assert kept and kept[0]["role"] == "user"
