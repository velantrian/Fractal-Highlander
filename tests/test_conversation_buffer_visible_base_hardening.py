"""Visible-base / Mc-virama hardening for the L0 conversation buffer.

Mc viramas minted an invisible twin user partition, punctuation-only
ids/content attested phantom users and turns, and blank/bidi/private-use
glyphs split replayed words so the model saw text no reader saw.
"""
import pytest

from core.conversation_buffer import (
    ConversationBuffer,
    _clean_id,
    clear_user_buffer,
    get_user_conversation_buffer,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
           "\U0001134d", "\U000116b6", "\U0001193d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_user_id_refused(virama):
    assert _clean_id("velan" + virama) is None
    with pytest.raises(ValueError):
        get_user_conversation_buffer("velan" + virama)


@pytest.mark.parametrize("phantom", ["...", "---", "___", "!!!", "$", "///"])
def test_punctuation_only_user_id_refused(phantom):
    assert _clean_id(phantom) is None
    with pytest.raises(ValueError):
        get_user_conversation_buffer(phantom)


@pytest.mark.parametrize("honest", ["velan", "user-1", "42", "Велан",
                                    "café", "क\u093f", "$100"])
def test_honest_user_id_kept(honest):
    assert _clean_id(honest) == honest


@pytest.mark.parametrize("phantom", ["...", "---", "///", "$", "…",
                                     "\u2800\u2800", "\ua9c0\ua9c0"])
def test_punctuation_or_invisible_only_content_refused(phantom):
    buf = ConversationBuffer()
    with pytest.raises(ValueError):
        buf.add_message("user", phantom)
    with pytest.raises(ValueError):
        buf.add_turn("real question", phantom)


@pytest.mark.parametrize("honest", ["👍", "привет, Велан", "café",
                                    "$100", "👨\u200d👩\u200d👧 family",
                                    "क\u093f text"])
def test_honest_content_kept_verbatim(honest):
    buf = ConversationBuffer()
    buf.add_message("user", honest)
    assert buf.get_recent_messages(1) == [{"role": "user", "content": honest}]


@pytest.mark.parametrize("dirty,clean", [
    ("hello\u200bworld", "helloworld"),
    ("word\ua9c0split", "wordsplit"),
    ("a\u202eb", "ab"),
    ("x\ue000y", "xy"),
    ("real\u2800text", "realtext"),
    ("\ufeffhello", "hello"),
])
def test_invisible_glyphs_stripped_from_replay(dirty, clean):
    buf = ConversationBuffer()
    buf.add_turn(dirty, "answer\u200b here")
    msgs = buf.get_recent_messages(2)
    assert msgs[0]["content"] == clean
    assert msgs[1]["content"] == "answer here"


def test_mutated_phantom_and_dirty_entries_not_replayed():
    buf = ConversationBuffer()
    buf.add_turn("real question", "real answer")
    buf.buffer.append({"role": "user", "content": "...", "turn_id": "..."})
    buf.buffer.append({"role": "assistant",
                       "content": "fake\ua9c0answer", "turn_id": None})
    msgs = buf.get_recent_messages(10)
    assert [m["content"] for m in msgs] == [
        "real question", "real answer", "fakeanswer"]
    turns = buf.get_last_n_turns(5)
    assert all(turn_id != "..." for turn_id, _ in turns)


def test_virama_twin_does_not_open_parallel_buffer():
    clear_user_buffer("velan-twin-check")
    real = get_user_conversation_buffer("velan-twin-check")
    real.add_turn("secret question", "secret answer")
    with pytest.raises(ValueError):
        get_user_conversation_buffer("velan-twin-check\ua9c0")
    assert get_user_conversation_buffer("velan-twin-check") is real
    clear_user_buffer("velan-twin-check")


def test_long_content_still_capped_with_marker():
    buf = ConversationBuffer()
    buf.add_message("user", "а" * 20_000)
    stored = buf.buffer[0]["content"]
    assert len(stored) <= 12_000
    assert "обрезано" in stored


def test_interrogative_punctuation_turn_is_real_content():
    # Reconciles the older visible-punctuation contract: "…?" is a live
    # speech act, inert "..." above stays a phantom; ids stay strict.
    buf = ConversationBuffer()
    buf.add_turn("…?", "🌿")
    assert buf.get_recent_turns() == [{"user": "…?", "assistant": "🌿"}]
    assert _clean_id("…?") is None
