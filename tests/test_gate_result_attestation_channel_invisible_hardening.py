"""GateResult constructor attestation + channel _text invisible payload.

Probed 2026-12-16: GateResult's seal was not attestation -- a direct
GateResult((secret,), ()) (or object.__new__ plus a recomputed seal)
rendered a denied fact without decide() ever running, because anyone
can construct the public dataclass and compute its seal. Channel
_text refused only bidi/surrogates, so tag-block payload spelled
instructions no reader saw inside an accepted message and
invisible-only text (ZWSP/tag/blank/format-Mn) attested a substantive
message nobody can read.
"""
import dataclasses
from types import MappingProxyType

import pytest

from core.access_gate import (AccessRequest, GateResult, MemoryFact,
                              decide, gate_facts, render_packet)
from core.channel_gateway import ChannelGateway, InboundMessage

SECRET = "SECRET-TEXT"


def _secret():
    return MemoryFact("F-SECRET", "velan", SECRET,
                      allowed_recipients=("wife",))


def _gateway():
    g = ChannelGateway()
    g.enable("local_file")
    return g


# --- GateResult attestation ------------------------------------------------

def test_direct_gate_result_construction_is_not_attested():
    secret = _secret()
    assert not decide(secret, AccessRequest("velan", "travel_agent")).allowed
    with pytest.raises(ValueError):
        GateResult((secret,), ())
    with pytest.raises(ValueError):
        GateResult((), ())


def test_bare_gate_result_with_recomputed_seal_is_not_attested():
    secret = _secret()
    bare = object.__new__(GateResult)
    object.__setattr__(bare, "allowed", (secret,))
    object.__setattr__(bare, "denied_ids", ())
    object.__setattr__(bare, "_seal", bare._compute_seal())
    with pytest.raises(ValueError):
        render_packet(bare)


def test_replace_on_honest_result_cannot_swap_allowed():
    secret = _secret()
    empty = gate_facts([secret], AccessRequest("velan", "travel_agent"))
    assert render_packet(empty) == ""
    with pytest.raises(ValueError):
        dataclasses.replace(empty, allowed=(secret,), denied_ids=())


def test_copied_attestation_over_different_content_is_refused():
    secret = _secret()
    empty = gate_facts([secret], AccessRequest("velan", "travel_agent"))
    with pytest.raises(ValueError):
        GateResult((secret,), (), empty._attestation)
    with pytest.raises(ValueError):
        GateResult((), (), 123)


def test_honest_gate_facts_paths_still_render_and_compare():
    secret = _secret()
    wife = gate_facts([secret], AccessRequest("velan", "wife"))
    assert SECRET in render_packet(wife)
    again = gate_facts([secret], AccessRequest("velan", "wife"))
    assert wife == again and hash(wife) == hash(again)
    assert "_attestation" not in repr(wife)
    denied = gate_facts([secret], AccessRequest("velan", "travel_agent"))
    assert render_packet(denied) == "" and denied.denied_ids == ("F-SECRET",)


def test_tampered_attested_result_still_refused_at_render():
    secret = _secret()
    result = gate_facts([secret], AccessRequest("velan", "travel_agent"))
    object.__setattr__(result, "allowed", (secret,))
    object.__setattr__(result, "denied_ids", ())
    with pytest.raises(ValueError):
        render_packet(result)


# --- channel _text invisible/tag payload -----------------------------------

@pytest.mark.parametrize("text", [
    "\u200b\u200b",                       # ZWSP only
    "\U000e0041\U000e0042",               # tag only
    "hi\U000e0069\U000e0067\U000e006e",   # tag payload embedded
    "hi" + "\u200b\u200c" * 20,           # zero-width payload embedded
    "\u2060\u2060",                       # word joiner only
    "\ufe0f",                             # variation selector only
    "\u2800\u115f",                       # blank glyphs only
    "\u180b",                             # format-Mn only
    "\u00ad",                             # soft hyphen only
    "\ue000",                             # private use only
    "hi\ue000",                           # private use embedded
    "hi\x00evil", "hi\x1b[31mred", "hi\x7fevil",   # Cc payload
    "hi\ua9c0",                           # foreign MC virama
    "\u200d", "\u200c",                   # joiner only, no visible base
])
def test_receive_refuses_invisible_and_tag_payload(text):
    with pytest.raises(ValueError):
        _gateway().receive("local_file", "someone", text)
    with pytest.raises(ValueError):
        InboundMessage("local_file", "someone", text)


@pytest.mark.parametrize("text", [
    "привет",
    "строка\n👩\u200d💻",          # ZWJ emoji sequence
    "❤\ufe0f",                    # VS16 presentation
    "✈\ufe0e",                    # VS15 presentation
    "می\u200cخواهم",               # ZWNJ in Persian word
    "...", "?", "👍",             # visible punctuation / emoji
    "a\r\nb", "a\tb",             # ordinary whitespace controls
    "\ua98f\ua9c0",                # native Javanese virama
])
def test_receive_honest_text_still_passes(text):
    m = _gateway().receive("local_file", "someone", text)
    assert m.text == text and m.origin_class == "untrusted"


def test_send_halts_invalid_on_tag_payload_not_approval():
    g = _gateway()
    r = g.send("local_file", "velan", "hi\U000e0069", None, "s1")
    assert r == {"status": "HALT", "reason": "invalid_request"}
    assert g.outbox == []


def test_mutated_outbox_tag_text_halts_at_use():
    g = _gateway()
    g.outbox.append(MappingProxyType(
        {"channel": "local_file", "to": "velan", "text": "hi\U000e0069"}))
    assert g.send("local_file", "velan", "hi", None, "s1")["status"] == "HALT"
