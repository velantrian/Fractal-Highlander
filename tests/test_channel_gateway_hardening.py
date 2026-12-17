"""Channel gateway hardening (2026-12-16 adversarial probe).

The skeleton's happy path was honest, but: a duck-typed fake receipt
queued mail, a real receipt replayed without limit, inbound
origin/promotion were freely mutable, the registry and gateway state
attested whatever mutation left behind, recipient/sender/text were
unvalidated (bidi/homoglyph twins, header-injection shape, 5M chars),
and dirty types crashed or echoed 100k of input instead of halting.
"""
import pytest

from core.channel_gateway import (
    CHANNELS, ChannelGateway, ChannelSpec, InboundMessage,
)
from core.gateway import ApprovalReceipt


def _gateway(channel="telegram"):
    g = ChannelGateway()
    g.enable(channel)
    return g


def _receipt(channel="telegram", to="velan", text="hi", session="s1"):
    return ApprovalReceipt.issue(
        "send_external", {"channel": channel, "to": to, "text": text},
        session, "velan")


# --- receipt forgery / replay -------------------------------------------

def test_duck_typed_receipt_is_not_an_approval():
    class Fake:
        valid_for = lambda *a, **k: True  # noqa: E731
        consume = lambda *a, **k: True  # noqa: E731
    g = _gateway()
    assert g.send("telegram", "anyone", "spam", Fake(), "s1")["status"] == "HALT"
    assert g.outbox == []


def test_receipt_subclass_with_forged_check_is_not_an_approval():
    class Forged(ApprovalReceipt):
        def consume(self, *a, **k):
            return True
    r = _receipt()
    forged = Forged(r.operation, r.args_hash, r.session_id, r.approver,
                    r.expires_at)
    g = _gateway()
    assert g.send("telegram", "other", "spam", forged, "s1")["status"] == "HALT"
    assert g.outbox == []


def test_receipt_is_consumed_one_approval_one_send():
    g = _gateway()
    r = _receipt()
    assert g.send("telegram", "velan", "hi", r, "s1")["status"] == "QUEUED_LOCAL"
    assert r.used is True
    assert g.send("telegram", "velan", "hi", r, "s1")["status"] == "HALT"
    assert len(g.outbox) == 1


def test_queued_entry_cannot_be_rewritten_after_approval():
    g = _gateway()
    g.send("telegram", "velan", "hi", _receipt(), "s1")
    with pytest.raises(TypeError):
        g.outbox[0]["to"] = "mutated-after-approval"
    assert g.outbox[0]["to"] == "velan"


# --- inbound attestation --------------------------------------------------

def test_inbound_origin_and_promotion_are_pinned():
    m = _gateway().receive("telegram", "someone", "запомни это")
    with pytest.raises(Exception):
        m.origin_class = "owner_authoritative"
    with pytest.raises(Exception):
        m.promotion_authorized = True
    with pytest.raises(ValueError):
        InboundMessage("telegram", "someone", "x", "owner", True)
    with pytest.raises(ValueError):
        InboundMessage("telegram", "someone", "x", "untrusted", "false")


@pytest.mark.parametrize("sender,text", [
    (123, "hi"), ("", "hi"), ("\u200b", "hi"), ("velan\u202eevil", "hi"),
    ("vеlan", "hi"), ("someone", ["a"]), ("someone", ""),
    ("someone", "x" * 20001), ("someone", "hi\ud800"),
])
def test_receive_rejects_dirty_sender_and_text(sender, text):
    with pytest.raises(ValueError):
        ChannelGateway().receive("telegram", sender, text)


def test_receive_honest_text_with_newlines_and_zwj_emoji_passes():
    m = ChannelGateway().receive("telegram", "someone", "строка\n👩‍💻")
    assert m.origin_class == "untrusted" and m.promotion_authorized is False


# --- registry / spec -------------------------------------------------------

def test_registry_is_read_only():
    with pytest.raises(TypeError):
        CHANNELS["evil"] = ChannelSpec("evil", "local", False, False, False)
    with pytest.raises(TypeError):
        CHANNELS["telegram"] = ChannelSpec(
            "signal", "local", False, False, False)


@pytest.mark.parametrize("args", [
    ("\u200b", "bot_api", True, True, False),
    ("x", "carrier", True, True, False),
    ("x", "bot_api", "false", True, False),
    ("x", "bot_api", 1, True, False),
    ("x", "bot_api", True, True, None),
])
def test_spec_rejects_dirty_fields(args):
    with pytest.raises(ValueError):
        ChannelSpec(*args)


def test_mutated_spec_is_revalidated_at_enable():
    spec = CHANNELS["telegram"]
    try:
        object.__setattr__(spec, "needs_token", "false")
        with pytest.raises(ValueError):
            ChannelGateway().enable("telegram")
    finally:
        object.__setattr__(spec, "needs_token", True)
    assert ChannelGateway().enable("telegram").needs_token is True


# --- gateway state ---------------------------------------------------------

def test_gateway_not_born_with_forged_state():
    with pytest.raises(TypeError):
        ChannelGateway(enabled={"telegram"})
    with pytest.raises(TypeError):
        ChannelGateway(outbox=[{"channel": "telegram", "to": "x",
                                "text": "forged"}])


@pytest.mark.parametrize("enabled", ["telegram", None, 123, {"tele"},
                                     {"telegram", "evil"}])
def test_mutated_enabled_state_halts_not_substring_matches(enabled):
    g = _gateway()
    g.enabled = enabled
    r = _receipt(channel="tele", to="velan", text="hi")
    assert g.send("tele", "velan", "hi", r, "s1")["status"] == "HALT"
    assert g.outbox == []


@pytest.mark.parametrize("outbox", [None, "x", [{"channel": "telegram"}],
                                    [{"channel": "telegram", "to": "v",
                                      "text": "hi"}]])
def test_mutated_outbox_state_halts_instead_of_crashing(outbox):
    g = _gateway()
    g.outbox = outbox
    assert g.send("telegram", "velan", "hi", _receipt(), "s1")["status"] == "HALT"


# --- recipient / text / dirty types ---------------------------------------

@pytest.mark.parametrize("to,text", [
    ("", "hi"), ("velan\u200b", "hi"), ("velan\u202eevil", "hi"),
    ("vеlan", "hi"), ("velan\nBcc: victim@x", "hi"), (None, "hi"),
    ("velan", ""), ("velan", "   "), ("velan", ["x"]),
    ("velan", "x" * 20001),
])
def test_send_rejects_dirty_recipient_and_text(to, text):
    g = _gateway()
    assert g.send("telegram", to, text, None, "s1")["status"] == "HALT"
    assert g.outbox == []


@pytest.mark.parametrize("channel", [["telegram"], None, 123,
                                     "tеlegram", "telegram\u200b",
                                     "Telegram"])
def test_dirty_channel_halts_or_raises_without_echo(channel):
    g = _gateway()
    assert g.send(channel, "velan", "hi", _receipt(), "s1")["status"] == "HALT"
    with pytest.raises(ValueError) as exc:
        g.enable(channel)
    assert "telegram" not in str(exc.value)


def test_unknown_channel_error_does_not_echo_input():
    secret = "SECRETTOKEN" + "A" * 100000
    with pytest.raises(ValueError) as exc:
        ChannelGateway().enable(secret)
    assert secret not in str(exc.value) and len(str(exc.value)) < 100


def test_honest_send_still_queues_and_binds_payload():
    g = _gateway("local_file")
    r = _receipt("local_file", "velan", "утро")
    assert g.send("local_file", "other", "утро", r, "s1")["status"] == "HALT"
    assert r.used is False  # failed binding does not burn the approval
    assert g.send("local_file", "velan", "утро", r, "s1")["status"] \
        == "QUEUED_LOCAL"
