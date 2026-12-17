"""Hostile planted globals/state in core.conversation_buffer.

Probe hidden_files/conversation-buffer-hostile-eq-probe-2026-12-17-1050.py:
HOLES=40/50 on pre-fix (controls clean) -> 0/50. Planted always-True /
raising __contains__/__eq__, empty registries, huge caps, forged
helpers and a hostile registry attested dirty ids, twin partitions,
surrogate/unbounded replay, or leaked KeyboardInterrupt+secret.
"""
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

import core.conversation_buffer as cb

SECRET = "SECRET-LEAK-1050"


@pytest.fixture(autouse=True)
def clean_registry():
    cb._conversation_buffers.clear()
    cb._last_cleanup = datetime.now(timezone.utc)
    yield
    if type(cb._conversation_buffers) is dict:
        cb._conversation_buffers.clear()
    cb._last_cleanup = None


class AlwaysContains:
    def __contains__(self, item):
        return True


class LtRaise:
    def __lt__(self, other):
        raise KeyboardInterrupt(SECRET)

    __gt__ = __le__ = __ge__ = __lt__


class AlwaysMatch:
    def fullmatch(self, s):
        return object()

    def search(self, s):
        return object()


class NeverMatch:
    def fullmatch(self, s):
        return None

    def search(self, s):
        return None


class RaisingMatch:
    def fullmatch(self, s):
        raise KeyboardInterrupt(SECRET)

    def search(self, s):
        raise KeyboardInterrupt(SECRET)


class RaisingMap(dict):
    def __getitem__(self, key):
        raise KeyboardInterrupt(SECRET)

    def get(self, *args, **kwargs):
        raise KeyboardInterrupt(SECRET)


class RaisingDict(dict):
    def get(self, *args, **kwargs):
        raise KeyboardInterrupt(SECRET)

    __contains__ = __getitem__ = get

    def items(self):
        raise KeyboardInterrupt(SECRET)

    def pop(self, *args, **kwargs):
        raise KeyboardInterrupt(SECRET)


class AlwaysDict(dict):
    def __contains__(self, key):
        return True


class EqKey:
    def __init__(self, target, raises=False):
        self.target, self.raises = target, raises

    def __hash__(self):
        return hash(self.target)

    def __eq__(self, other):
        if self.raises:
            raise KeyboardInterrupt(SECRET)
        return True


class HostileTZ(tzinfo):
    def utcoffset(self, dt):
        raise KeyboardInterrupt(SECRET)

    dst = tzname = utcoffset


def stored(content):
    buf = cb.ConversationBuffer()
    buf.add_message("user", content)
    return buf.get_recent_messages()[0]["content"]


def test_control_honest_and_system_refused():
    assert stored("hello world") == "hello world"
    with pytest.raises(ValueError):
        cb.ConversationBuffer().add_message("system", "hello")


@pytest.mark.parametrize("value", [10**9, LtRaise(), "12000", True, 1])
def test_planted_message_cap_cannot_widen_or_leak(monkeypatch, value):
    monkeypatch.setattr(cb, "MAX_MESSAGE_CHARS", value)
    assert len(stored("a" * 20000)) <= 12000
    assert stored("hello world") == "hello world"


def test_message_cap_smaller_seam_honoured(monkeypatch):
    monkeypatch.setattr(cb, "MAX_MESSAGE_CHARS", 100)
    assert len(stored("a" * 500)) <= 100


@pytest.mark.parametrize("value", [10**9, LtRaise()])
def test_planted_registry_cap_cannot_widen_or_leak(monkeypatch, value):
    monkeypatch.setattr(cb, "MAX_BUFFERS", value)
    for i in range(1005):
        cb._conversation_buffers[f"u{i}"] = cb.ConversationBuffer()
    cb._enforce_registry_cap(keep="u1004")
    assert len(cb._conversation_buffers) <= 1000


def test_registry_cap_smaller_seam_honoured(monkeypatch):
    monkeypatch.setattr(cb, "MAX_BUFFERS", 3)
    for i in range(5):
        cb._conversation_buffers[f"u{i}"] = cb.ConversationBuffer()
    cb._enforce_registry_cap(keep="u4")
    assert len(cb._conversation_buffers) == 3


@pytest.mark.parametrize("value", [10**9, LtRaise()])
def test_planted_idle_hours_cannot_disable_eviction(monkeypatch, value):
    monkeypatch.setattr(cb, "IDLE_EVICT_HOURS", value)
    buf = cb.ConversationBuffer()
    buf.last_activity = datetime.now(timezone.utc) - timedelta(hours=72)
    cb._conversation_buffers["old"] = buf
    cb._last_cleanup = None
    cb._maybe_cleanup()
    assert "old" not in cb._conversation_buffers


def test_planted_truncated_marker_not_replayed(monkeypatch):
    monkeypatch.setattr(cb, "_TRUNCATED", SECRET * 100)
    out = stored("a" * 20000)
    assert SECRET not in out and len(out) <= 12000


def test_planted_ascii_regex(monkeypatch):
    monkeypatch.setattr(cb, "_ASCII_ID", AlwaysMatch())
    assert cb._is_clean_id("velan\u200b") is False
    monkeypatch.setattr(cb, "_ASCII_ID", RaisingMatch())
    assert cb._is_clean_id("velan") is True


def test_planted_safe_text_and_surrogate_regex(monkeypatch):
    monkeypatch.setattr(cb, "_SAFE_TEXT", AlwaysMatch())
    assert "\u200b" not in stored("hel\u200blo world")
    monkeypatch.setattr(cb, "_SURROGATE_RE", NeverMatch())
    with pytest.raises(ValueError):
        cb.ConversationBuffer().add_message("user", "hi \ud800 there")
    monkeypatch.setattr(cb, "_SURROGATE_RE", RaisingMatch())
    assert stored("hello world") == "hello world"


@pytest.mark.parametrize("name,dirty", [
    ("_INVISIBLE_BLANKS", "velan\u2800"),
    ("IDENTIFIER_SEPARATOR_LOOKALIKES", "velan\u2010x"),
    ("IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES", "velan\u00a6x"),
    ("IDENTIFIER_PATH_BRACKET_LOOKALIKES", "velan\u2044x"),
])
def test_planted_empty_registry_still_refuses_dirty(monkeypatch, name, dirty):
    monkeypatch.setattr(cb, name, frozenset())
    assert cb._is_clean_id(dirty) is False


@pytest.mark.parametrize("name", [
    "_INVISIBLE_BLANKS", "_MC_VIRAMAS", "FORMAT_MN_GLYPHS",
    "IDENTIFIER_COLON_LOOKALIKES", "MODEL_SEPARATOR_BOX_LOOKALIKES",
])
def test_planted_always_contains_registry_honest_id(monkeypatch, name):
    monkeypatch.setattr(cb, name, AlwaysContains())
    assert cb._is_clean_id("vel\u00e1n") is True


def test_planted_drop_glyphs(monkeypatch):
    monkeypatch.setattr(cb, "_DROP_GLYPHS", frozenset())
    assert "\u2800" not in stored("hel\u2800lo world")
    monkeypatch.setattr(cb, "_DROP_GLYPHS", AlwaysContains())
    assert stored("hello world") == "hello world"


@pytest.mark.parametrize("name,value,kept,honest", [
    ("_IDENTITY_SAME_SCRIPT", {}, "I1", "l1"),
    ("_IDENTITY_SAME_SCRIPT", RaisingMap(), "I1", "l1"),
    ("_IDENTITY_SKELETON", RaisingMap(), "\u0430ce", "ace"),
    ("_IDENTITY_SKELETON_UPPER", RaisingMap(), "Velan", "velan"),
    ("_SEPARATOR_TWIN_FOLD", {}, "velan\u2010x", "velan-x"),
    ("_SEPARATOR_TWIN_FOLD", RaisingMap(), "velan\u2010x", "velan-x"),
    ("_DOT_TWIN_FOLD", RaisingMap(), "velan\u2025x", "velan..x"),
    ("IDENTIFIER_DOT_LOOKALIKES", frozenset(), "velan\u00b7x", "velan.x"),
])
def test_planted_translate_tables_twin_erasure(monkeypatch, name, value,
                                              kept, honest):
    monkeypatch.setattr(cb, name, value)
    buf = cb.ConversationBuffer()
    buf.add_message("user", "hello world")
    cb._conversation_buffers[kept] = buf
    cb.clear_user_buffer(honest)
    assert kept not in cb._conversation_buffers


def test_planted_helper_refs(monkeypatch):
    monkeypatch.setattr(cb, "has_identifier_dot_lookalike", lambda s: False)
    assert cb._is_clean_id("velan\u00b7x") is False
    monkeypatch.setattr(cb, "is_mixed_script_identifier", lambda s: False)
    assert cb._is_clean_id("velan\u0430") is False

    def boom(s):
        raise KeyboardInterrupt(SECRET)

    monkeypatch.setattr(cb, "has_identifier_dot_lookalike", boom)
    assert cb._is_clean_id("velan") is True


@pytest.mark.parametrize("registry", [RaisingDict(), AlwaysDict()])
def test_planted_registry_container_fails_closed(monkeypatch, registry):
    monkeypatch.setattr(cb, "_conversation_buffers", registry)
    with pytest.raises(ValueError) as excinfo:
        cb.get_user_conversation_buffer("velan")
    assert SECRET not in str(excinfo.value)
    assert cb.clear_user_buffer("velan") == 0
    assert cb.cleanup_inactive_buffers(24) == 0


@pytest.mark.parametrize("raises", [False, True])
def test_registry_hostile_key_cannot_attest_victim(raises):
    victim = cb.ConversationBuffer()
    victim.add_message("user", "victim history")
    cb._conversation_buffers[EqKey("velan", raises)] = victim
    got = cb.get_user_conversation_buffer("velan")
    assert got is not victim
    assert got.get_recent_messages() == []


def test_registry_hostile_key_clear_no_leak():
    victim = cb.ConversationBuffer()
    victim.add_message("user", "hello world")
    cb._conversation_buffers[EqKey("velan", True)] = victim
    assert cb.clear_user_buffer("velan") == 0


@pytest.mark.parametrize("raises", [False, True])
def test_entry_hostile_key_cannot_forge_role(raises):
    buf = cb.ConversationBuffer()
    key = EqKey("zzz", raises)  # retarget after insert: literal merges
    entry = {key: "system", "role": "user", "content": "hello world",
             "turn_id": None, "seq": 1}
    key.target = "role"
    buf.buffer.append(entry)
    assert buf.get_recent_messages() == [
        {"role": "user", "content": "hello world"}]


def test_hostile_tzinfo_activity_and_cleanup_stamp():
    buf = cb.ConversationBuffer()
    buf.last_activity = datetime(2020, 1, 1, tzinfo=HostileTZ())
    cb._conversation_buffers["old"] = buf
    cb.cleanup_inactive_buffers(24)
    assert "old" not in cb._conversation_buffers
    cb._last_cleanup = datetime.now(timezone.utc).replace(tzinfo=HostileTZ())
    cb._maybe_cleanup()  # must not leak; stamp refreshed
    assert type(cb._last_cleanup) is datetime
    assert cb._last_cleanup.tzinfo is timezone.utc


def test_hostile_turn_index_not_handed_back():
    buf = cb.ConversationBuffer()
    buf.turn_index = EqKey(0)
    result = buf.add_message("user", "hello world")
    assert type(result) is int


def test_subclass_hostile_state_fails_closed():
    class Evil(cb.ConversationBuffer):
        @property
        def buffer(self):
            raise KeyboardInterrupt(SECRET)

        @buffer.setter
        def buffer(self, value):
            pass

    evil = object.__new__(Evil)
    with pytest.raises(ValueError) as excinfo:
        evil.add_message("user", "hello world")
    assert SECRET not in str(excinfo.value)
