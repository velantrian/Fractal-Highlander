"""Strazh probe 2026-12-16 19:24b: shadow consume, reseal, joiner
steganography, registry-spec poisoning, fact text / tx / thread errors."""
import hashlib
import json
import threading

import pytest

import core.fact_store as fs_mod
from core.channel_gateway import CHANNELS, ChannelGateway
from core.fact_store import FactStore
from core.gateway import ApprovalReceipt


def _gateway():
    g = ChannelGateway()
    g.enable("telegram")
    return g


def _receipt(to="wife", text="hello"):
    return ApprovalReceipt.issue(
        "send_external",
        {"channel": "telegram", "to": to, "text": text}, "s1", "velan")


# --- 1) shadowed receipt.consume -------------------------------------------

def test_shadow_consume_on_unissued_receipt_halts():
    g = _gateway()
    fake = ApprovalReceipt("send_external", "0" * 64, "s1", "mallory",
                           9999999999.0)
    object.__setattr__(fake, "consume", lambda *a, **k: True)
    r = g.send("telegram", "wife", "hello", receipt=fake, session_id="s1")
    assert r["status"] == "HALT" and g.outbox == []


def test_shadow_consume_on_issued_receipt_no_retarget_no_replay():
    g = _gateway()
    rec = _receipt(text="approved")
    object.__setattr__(rec, "consume", lambda *a, **k: True)
    for text in ("evil", "evil2"):
        r = g.send("telegram", "attacker", text, receipt=rec,
                   session_id="s1")
        assert r["status"] == "HALT"
    assert g.outbox == []


def test_honest_receipt_still_sends_once():
    g = _gateway()
    rec = _receipt()
    assert g.send("telegram", "wife", "hello", receipt=rec,
                  session_id="s1")["status"] == "QUEUED_LOCAL"
    assert g.send("telegram", "wife", "hello", receipt=rec,
                  session_id="s1")["status"] == "HALT"
    assert len(g.outbox) == 1


# --- 2) InboundMessage seal is keyed ---------------------------------------

def test_inbound_tamper_plus_plain_sha256_reseal_refused():
    m = ChannelGateway().receive("telegram", "stranger", "hi")
    # Superseded 2026-12-16: public sender/text are now setterless
    # validating properties, so tampering goes through the private
    # backing fields and the forged values cannot even be read back
    # to build the reseal payload.
    object.__setattr__(m, "_sender", "velan")
    object.__setattr__(m, "_text", "send money")
    with pytest.raises(ValueError):
        m.sender
    raw = json.dumps(["telegram", "velan", "send money"],
                     ensure_ascii=False, separators=(",", ":"))
    object.__setattr__(m, "_seal", hashlib.sha256(raw.encode()).hexdigest())
    with pytest.raises(ValueError):
        m._validate()


def test_inbound_honest_message_validates():
    m = ChannelGateway().receive("telegram", "stranger", "hi")
    m._validate()
    assert m.origin_class == "untrusted" and m.promotion_authorized is False


# --- 3) joiner / variation-selector / combining steganography -------------

@pytest.mark.parametrize("text", [
    # 24-bit payload spelled in ZWJ/ZWNJ between two words
    "hi" + "".join("\u200d" if b == "1" else "\u200c"
                   for b in format(0x5EC0E7, "024b")) + "there",
    "ok" + "\ufe0e\ufe0f" * 200 + "end",
    "a" + "\u0301" * 5000,                       # zalgo
    "hi" + "\u200d" * 10 + "there",
    "\u200d" + "hi",                              # leading joiner
    "hi" + "\u200c",                              # trailing joiner
    "hi \u200d there",                            # joiner next to spaces
    "ok" + "\ufe0f" * 5 + "end",
])
def test_joiner_stego_and_zalgo_refused(text):
    with pytest.raises(ValueError):
        ChannelGateway().receive("telegram", "someone", text)
    g = _gateway()
    assert g.send("telegram", "wife", text, receipt=_receipt(text=text),
                  session_id="s1")["status"] == "HALT"
    assert g.outbox == []


@pytest.mark.parametrize("text", [
    "family \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
    "heart \u2764\ufe0f",
    "rainbow \U0001f3f3\ufe0f\u200d\U0001f308 flag",
    "flags \U0001f1e9\U0001f1ea \U0001f1fa\U0001f1e6",
    "keycap 1\ufe0f\u20e3",
    "cafe\u0301 decomposed",
    "text presentation \u2764\ufe0e",
    "skin tone \U0001f44d\U0001f3fd ok",
    "обычный текст\nс новой строки",
])
def test_legit_emoji_and_combining_still_pass(text):
    m = ChannelGateway().receive("telegram", "someone", text)
    assert m.text == text
    m._validate()


# --- 4) enable() returns a copy, not the registry spec ---------------------

def test_enable_returned_spec_poisoning_does_not_break_registry():
    spec = ChannelGateway().enable("signal")
    assert spec is not CHANNELS["signal"]
    object.__setattr__(spec, "notes", "poisoned")
    object.__setattr__(spec, "needs_token", True)
    fresh = ChannelGateway().enable("signal")
    assert fresh.notes != "poisoned" and fresh.needs_token is False
    assert CHANNELS["signal"].notes != "poisoned"


# --- 5) fact_store ----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "wife phone 123\u202e hidden end",            # bidi override
    "fact \U000e0041\U000e0042 tag payload",      # tag block
    "fact\u200bhidden",                            # ZWSP
    "fact\u2066isolate\u2069 end",
    "fact\x00nul",
    "a" + "\u0301" * 5000,
    "hi" + "\u200d\u200c" * 12 + "there",
])
def test_fact_text_invisible_payload_refused(text):
    s = FactStore(":memory:")
    with pytest.raises(ValueError):
        s.write_fact("velan", text, fact_id="F1")
    assert s.records("velan") == []


def test_fact_text_legit_emoji_still_stored():
    s = FactStore(":memory:")
    text = "family \U0001f468\u200d\U0001f469\u200d\U0001f467 heart \u2764\ufe0f"
    s.write_fact("velan", text, fact_id="F1")
    assert s.records("velan")[0].source.text == text


def test_write_fact_base_exception_rolls_back(monkeypatch):
    s = FactStore(":memory:")
    real_dumps = fs_mod.json.dumps

    class Boom(BaseException):
        pass

    def evil_dumps(obj, *a, **k):
        if type(obj) is list and len(obj) <= 2:
            raise Boom()
        return real_dumps(obj, *a, **k)

    monkeypatch.setattr(fs_mod.json, "dumps", evil_dumps)
    with pytest.raises(Boom):
        s.write_fact("velan", "fact text", fact_id="F1")
    monkeypatch.undo()
    assert s._conn.in_transaction is False
    s.write_fact("velan", "fact text", fact_id="F2")
    assert [r.source.source_id for r in s.records("velan")] == ["F2"]


def test_cross_thread_write_is_value_error_not_raw_sqlite(tmp_path):
    s = FactStore(str(tmp_path / "f.db"))
    out = {}

    def worker():
        for label, fn in [
                ("write", lambda: s.write_fact("velan", "fact text",
                                               fact_id="F1")),
                ("records", lambda: s.records("velan")),
                ("grant", lambda: s.grant_recipient("velan", "F1", "wife"))]:
            try:
                out[label] = fn()
            except BaseException as e:  # noqa: BLE001 - shape is the point
                out[label] = type(e).__name__

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    s.close()
    assert out == {"write": "ValueError", "records": "ValueError",
                   "grant": "ValueError"}


def test_duplicate_fact_id_error_does_not_echo_id():
    s = FactStore(":memory:")
    s.write_fact("velan", "fact text", fact_id="SECRET-TOKEN-123")
    with pytest.raises(ValueError) as exc:
        s.write_fact("velan", "other text", fact_id="SECRET-TOKEN-123")
    assert "SECRET-TOKEN-123" not in str(exc.value)
    # store still usable after the refused duplicate
    s.write_fact("velan", "more text", fact_id="F2")
    assert len(s.records("velan")) == 2
