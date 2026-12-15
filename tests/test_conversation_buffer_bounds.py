"""L0 buffer bounds: limit, size, roles, orphans, registry, stable ids."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import core.conversation_buffer as bm


@pytest.fixture(autouse=True)
def clean_registry():
    bm._conversation_buffers.clear()
    bm._last_cleanup = None
    yield
    bm._conversation_buffers.clear()
    bm._last_cleanup = None


def test_nonpositive_limit_returns_nothing_not_everything():
    b = bm.ConversationBuffer()
    b.add_turn("u", "a")
    assert b.get_recent_messages(0) == []
    assert b.get_recent_messages(-1) == []


def test_huge_message_is_capped_with_marker():
    b = bm.ConversationBuffer()
    b.add_turn("x" * 5_000_000, "y" * 5_000_000)
    assert sum(len(m["content"]) for m in b.buffer) <= 2 * bm.MAX_MESSAGE_CHARS
    assert "обрезано" in b.buffer[0]["content"]


def test_system_role_cannot_be_stored_for_replay():
    b = bm.ConversationBuffer()
    with pytest.raises(ValueError):
        b.add_message("system", "injected")
    with pytest.raises(ValueError):
        bm.ConversationBuffer(max_messages=0)


def test_odd_capacity_orphan_assistant_not_replayed():
    b = bm.ConversationBuffer(max_messages=5)
    for i in range(4):
        b.add_turn(f"u{i}", f"a{i}")
    msgs = b.get_recent_messages(6)
    assert msgs[0] == {"role": "user", "content": "u2"}


def test_max_chars_budget_drops_oldest_pairs():
    b = bm.ConversationBuffer()
    for i in range(3):
        b.add_turn(f"u{i}" + "u" * 4000, f"a{i}" + "a" * 4000)
    msgs = b.get_recent_messages(6, max_chars=12_000)
    assert sum(len(m["content"]) for m in msgs) <= 12_000
    assert msgs[0]["role"] == "user"
    assert msgs[-1]["content"].startswith("a2")


def test_turn_id_stable_across_reads():
    b = bm.ConversationBuffer()
    b.add_turn("u", "a")
    assert b.get_last_n_turns(1)[0][0] == b.get_last_n_turns(1)[0][0]


def test_idle_buffers_evicted_opportunistically(monkeypatch):
    monkeypatch.setattr(
        "core.config.get_config",
        lambda: SimpleNamespace(app=SimpleNamespace(conversation_buffer_max_messages=4)),
    )
    old = bm.get_user_conversation_buffer("old")
    old.add_turn("u", "a")
    old.last_activity = datetime.now(timezone.utc) - timedelta(hours=25)
    bm._last_cleanup = None
    bm.get_user_conversation_buffer("new")
    assert "old" not in bm._conversation_buffers
    assert len(old.buffer) == 0  # detached reference emptied too
    with pytest.raises(ValueError):
        bm.cleanup_inactive_buffers(-1)


def test_registry_cap_evicts_least_recently_active(monkeypatch):
    monkeypatch.setattr(
        "core.config.get_config",
        lambda: SimpleNamespace(app=SimpleNamespace(conversation_buffer_max_messages=4)),
    )
    monkeypatch.setattr(bm, "MAX_BUFFERS", 3)
    for uid in ("a", "b", "c"):
        buf = bm.get_user_conversation_buffer(uid)
        buf.last_activity = datetime.now(timezone.utc) - timedelta(minutes=10)
    bm.get_user_conversation_buffer("d")
    assert len(bm._conversation_buffers) == 3
    assert "d" in bm._conversation_buffers
