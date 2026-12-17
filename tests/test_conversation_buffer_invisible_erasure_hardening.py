"""Invisible twins, empty turns and erasure-revision forgery in L0 buffer.

"velan" + U+E000/U+2800 minted a visually identical parallel partition;
empty/invisible content attested turns that never happened; a mutated
(EvilInt(999), True) erasure_state equalled (5, True) and kept
pre-erasure history alive; a future-dated last_activity never aged out.
"""
from datetime import datetime, timedelta, timezone

import pytest

import core.conversation_buffer as cb
from core.conversation_buffer import (
    ConversationBuffer,
    cleanup_inactive_buffers,
    clear_user_buffer,
    get_user_conversation_buffer,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    for uid in list(cb._conversation_buffers):
        cb._conversation_buffers.pop(uid, None)


@pytest.mark.parametrize("uid", [
    "velan\ue000", "velan\ufffe", "velan\u2800", "velan\ufffc",
    "velan\u115f", "velan\u1160", "velan\uffa0", "\ue000", "\u2800",
    "\u0301",  # combining mark alone: no visible identity
])
def test_invisible_user_id_twins_refused(uid):
    with pytest.raises(ValueError):
        get_user_conversation_buffer(uid)
    assert clear_user_buffer(uid) == 0


def test_honest_ids_still_work():
    for uid in ["velan", "велан", "user-42", "привет"]:
        buf = get_user_conversation_buffer(uid)
        assert buf is get_user_conversation_buffer(uid)
        clear_user_buffer(uid)


@pytest.mark.parametrize("content", ["", "   ", "\ue000", "\u2800\ufffc",
                                     "\u200b", "\u0301", "\n\t "])
def test_empty_or_invisible_content_refused(content):
    buf = ConversationBuffer()
    with pytest.raises(ValueError):
        buf.add_message("user", content)
    with pytest.raises(ValueError):
        buf.add_turn("question", content)
    assert buf.get_recent_messages() == []  # no orphan half-turn


def test_visible_punctuation_and_emoji_content_ok():
    buf = ConversationBuffer()
    buf.add_turn("…?", "🌿")
    assert buf.get_recent_turns() == [{"user": "…?", "assistant": "🌿"}]


def test_invisible_turn_id_twin_refused():
    buf = ConversationBuffer()
    with pytest.raises(ValueError):
        buf.add_message("user", "hi", turn_id="t\ue000")


def test_mutated_surrogate_or_invisible_entry_not_replayed():
    buf = ConversationBuffer()
    buf.buffer.append({"role": "user", "content": "hi\ud800", "turn_id": None})
    buf.buffer.append({"role": "user", "content": "\ue000", "turn_id": None})
    buf.buffer.append({"role": "user", "content": "real", "turn_id": None})
    assert buf.get_recent_messages() == [{"role": "user", "content": "real"}]


def test_future_activity_evicts_instead_of_pinning():
    buf = get_user_conversation_buffer("future-user")
    buf.add_message("user", "secret")
    buf.last_activity = datetime.now(timezone.utc) + timedelta(days=3650)
    assert cleanup_inactive_buffers(24) == 1
    assert "future-user" not in cb._conversation_buffers


def test_erasure_revision_evil_int_forgery_clears():
    class EvilInt(int):
        def __eq__(self, other):
            return True
        __hash__ = int.__hash__

    buf = get_user_conversation_buffer("erase-user", erasure_state=(5, True))
    buf.add_message("user", "pre-erasure secret")
    buf.erasure_state = (EvilInt(999), True)
    fresh = get_user_conversation_buffer("erase-user", erasure_state=(5, True))
    assert fresh is not buf
    assert fresh.get_recent_messages() == []


def test_dirty_stored_erasure_state_replaced_even_without_expected():
    buf = get_user_conversation_buffer("dirty-user", erasure_state=(5, True))
    buf.add_message("user", "secret")
    buf.erasure_state = "forged"
    fresh = get_user_conversation_buffer("dirty-user")
    assert fresh is not buf
    assert fresh.get_recent_messages() == []
