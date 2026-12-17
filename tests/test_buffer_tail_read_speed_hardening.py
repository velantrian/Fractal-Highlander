"""Tail reads must not revalidate the whole L0 buffer (2026-12-16).

get_recent_messages(6) on a 100-entry buffer of ~9.5k Cyrillic
messages took ~500 ms: _clean_entries stripped/validated every entry
although only the last few are replayed. Fast answer first: validate
only the tail that can appear in the result. Pairing is unchanged:
an adjacent user->assistant pair is forced (the assistant can only
pair with the user before it), so scanning from the tail finds the
same last turns as the forward greedy scan.
"""
import core.conversation_buffer as cb
from core.conversation_buffer import ConversationBuffer, _strip_invisible


def _big_buffer(n=100):
    buf = ConversationBuffer(max_messages=n)
    for i in range(n):
        buf.buffer.append({
            "seq": i + 1,
            "role": "user" if i % 2 == 0 else "assistant",
            "content": "привет мир это тест " * 500,
            "turn_id": None,
        })
    return buf


def _count_strips(monkeypatch):
    calls = []
    real = cb._strip_invisible

    def counting(text):
        calls.append(len(text))
        return real(text)

    monkeypatch.setattr(cb, "_strip_invisible", counting)
    return calls


def test_recent_messages_validates_only_tail(monkeypatch):
    buf = _big_buffer()
    calls = _count_strips(monkeypatch)
    recent = buf.get_recent_messages(6)
    assert [m["role"] for m in recent] == ["user", "assistant"] * 3
    assert len(calls) <= 6


def test_recent_turns_validates_only_tail(monkeypatch):
    buf = _big_buffer()
    calls = _count_strips(monkeypatch)
    turns = buf.get_recent_turns(3)
    assert len(turns) == 3
    assert len(calls) <= 7


def test_last_n_turns_validates_only_tail(monkeypatch):
    buf = _big_buffer()
    calls = _count_strips(monkeypatch)
    turns = buf.get_last_n_turns(3)
    assert len(turns) == 3
    assert len(calls) <= 7


def test_tail_reads_match_forward_semantics_with_mutation():
    buf = ConversationBuffer(max_messages=50)
    rows = [
        ("assistant", "orphan answer"),
        ("user", "first question"),
        ("user", "second question"),
        ("assistant", "second answer"),
        ("system", "forged system"),
        ("assistant", "extra answer"),
        ("user", "..."),  # phantom, dropped
        ("user", "third question"),
        ("assistant", "third answer"),
        ("user", "unanswered"),
    ]
    for i, (role, content) in enumerate(rows):
        buf.buffer.append({"seq": i + 1, "role": role,
                           "content": content, "turn_id": None})
    assert buf.get_recent_turns(10) == [
        {"user": "second question", "assistant": "second answer"},
        {"user": "third question", "assistant": "third answer"},
    ]
    assert buf.get_recent_turns(1) == [
        {"user": "third question", "assistant": "third answer"}]
    assert [m["content"] for m in buf.get_recent_messages(3)] == [
        "third question", "third answer", "unanswered"]
    # Leading assistant inside the window is still dropped as orphan.
    assert [m["content"] for m in buf.get_recent_messages(4)] == [
        "third question", "third answer", "unanswered"]
    last = buf.get_last_n_turns(1)
    assert len(last) == 1 and "third question" in last[0][1]


def test_strip_invisible_safe_text_fast_path_identity():
    for text in ("hello world", "привет мир, как дела?",
                 "café — naïve… «привет» €100", "你好世界 こんにちは",
                 "emoji 😀 ok", "Ωμέγα αβγ"):
        assert _strip_invisible(text) is text


def test_strip_invisible_still_drops_hidden_glyphs():
    assert _strip_invisible("he\u200bllo") == "hello"        # ZWSP
    assert _strip_invisible("hel\u00adlo") == "hello"        # soft hyphen
    assert _strip_invisible("hel\u0378lo") == "hello"        # unassigned Cn
    assert _strip_invisible("hel\ue000lo") == "hello"        # private use Co
    assert _strip_invisible("hel\u034flo") == "hello"        # blank Mn
    assert _strip_invisible("hel\u180blo") == "hello"        # FORMAT_MN
    assert _strip_invisible("hel\ua9c0lo") == "hello"        # Mc virama
    assert _strip_invisible("hel\u202elo") == "hello"        # bidi override
    assert _strip_invisible("a\rb") == "a\nb"
    assert _strip_invisible("a\u200db") == "a\u200db"        # ZWJ stays


def test_add_message_visible_check_unchanged():
    buf = ConversationBuffer(max_messages=10)
    buf.add_message("user", "?")
    for bad in ("...", "\u200b\u034f", "   ", "\U00013441"):
        try:
            buf.add_message("user", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"phantom accepted: {bad!r}")
