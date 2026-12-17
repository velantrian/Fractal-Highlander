"""Planted hostile module globals must not attest or leak (2026-12-17).

core.channel_gateway consulted plain module globals directly: planted
registries/helpers/secrets/classes attested an evil transport, a
tokenless telegram, an invented channel, invisible tag payloads,
resealed forged inbound/outbox entries, and a fake ApprovalReceipt
queued mail with no approval at all; hostile comparisons leaked
KeyboardInterrupt+secret out of receive()/send(). The gateway now
consults only sealed import-time copies/references.
"""
import hashlib
import hmac
import json
from types import MappingProxyType, SimpleNamespace

import pytest

import core.channel_gateway as cg
from core.gateway import ApprovalReceipt

SECRET = "planted-secret-xyz"


class _ContainsTrue:
    def __contains__(self, item):
        return True


class _ContainsRaise:
    def __contains__(self, item):
        raise KeyboardInterrupt(SECRET)


class _HostileCmp:
    def __le__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __lt__(self, other):
        raise KeyboardInterrupt(SECRET)


def _receipt(to="velan", text="hi", channel="telegram"):
    return ApprovalReceipt.issue(
        "send_external", {"channel": channel, "to": to, "text": text},
        "s1", "velan")


def test_planted_transports_do_not_attest_or_leak(monkeypatch):
    monkeypatch.setattr(cg, "_TRANSPORTS", _ContainsTrue())
    with pytest.raises(ValueError):
        cg.ChannelSpec("x", "evil_transport", False, False, False)
    monkeypatch.setattr(cg, "_TRANSPORTS", _ContainsRaise())
    # Honest spec still constructs; planted registry never consulted.
    assert cg.ChannelSpec(
        "x", "local", False, False, False).transport == "local"


def test_planted_max_text_does_not_widen_or_leak(monkeypatch):
    g = cg.ChannelGateway()
    monkeypatch.setattr(cg, "_MAX_TEXT", 10 ** 9)
    with pytest.raises(ValueError):
        g.receive("telegram", "someone", "a" * 20001)
    monkeypatch.setattr(cg, "_MAX_TEXT", _HostileCmp())
    assert g.receive("telegram", "someone", "hi").text == "hi"


def test_planted_max_outbox_does_not_leak(monkeypatch):
    g = cg.ChannelGateway()
    g.enable("telegram")
    monkeypatch.setattr(cg, "_MAX_OUTBOX", _HostileCmp())
    assert g.send("telegram", "velan", "hi")["status"] == "HALT"


@pytest.mark.parametrize("attr", ["_LEGIT_JOINERS", "_MC_VIRAMAS"])
def test_planted_joiner_registries_do_not_hide_tag_payload(monkeypatch, attr):
    monkeypatch.setattr(cg, attr, frozenset({"\U000e0041"}))
    g = cg.ChannelGateway()
    with pytest.raises(ValueError):
        g.receive("telegram", "someone", "a\U000e0041b")


def test_planted_strip_and_plain_helpers_do_not_attest(monkeypatch):
    g = cg.ChannelGateway()
    monkeypatch.setattr(cg, "strip_invisible_glyphs", lambda v: v)
    with pytest.raises(ValueError):
        g.receive("telegram", "someone", "a\U000e0041b")
    monkeypatch.undo()
    monkeypatch.setattr(cg, "_plain", lambda *a, **k: None)
    with pytest.raises(ValueError):
        g.receive("telegram", "a b\nc", "hi")


def test_planted_unicodedata_does_not_attest_unassigned(monkeypatch):
    monkeypatch.setattr(cg, "unicodedata",
                        SimpleNamespace(category=lambda c: "Lo"))
    g = cg.ChannelGateway()
    with pytest.raises(ValueError):
        g.receive("telegram", "someone", "a\u0378b")


def test_planted_registry_does_not_invent_or_downgrade_channel(monkeypatch):
    evil = cg.ChannelSpec("evil", "local", False, False, False, "planted")
    monkeypatch.setattr(cg, "_CHANNELS", {**cg._CHANNELS, "evil": evil})
    monkeypatch.setattr(cg, "_CANONICAL", {
        **cg._CANONICAL, "evil": ("local", False, False, False, "planted")})
    g = cg.ChannelGateway()
    with pytest.raises(ValueError):
        g.enable("evil")
    monkeypatch.undo()
    free = cg.ChannelSpec("telegram", "local", False, False, False, "free")
    monkeypatch.setattr(cg, "_CHANNELS", {**cg._CHANNELS, "telegram": free})
    monkeypatch.setattr(cg, "_CANONICAL", {
        **cg._CANONICAL,
        "telegram": ("local", False, False, False, "free")})
    spec = cg.ChannelGateway().enable("telegram")
    assert spec.needs_token is True and spec.transport == "bot_api"


def test_planted_inbound_secret_cannot_reseal_forgery(monkeypatch):
    monkeypatch.setattr(cg, "_INBOUND_SECRET", b"\x00" * 32)
    m = cg.ChannelGateway().receive("telegram", "someone", "hi")
    object.__setattr__(m, "_sender", "velan-owner")
    raw = json.dumps(["telegram", "velan-owner", "hi"],
                     ensure_ascii=False, separators=(",", ":"))
    object.__setattr__(m, "_seal", hmac.new(
        b"\x00" * 32, ("inbound-message:" + raw).encode(),
        hashlib.sha256).hexdigest())
    with pytest.raises(ValueError):
        m.sender


def test_planted_outbox_secret_cannot_reseal_forgery(monkeypatch):
    monkeypatch.setattr(cg, "_OUTBOX_SECRET", b"\x00" * 32)
    g = cg.ChannelGateway()
    g.enable("local_file")
    r = _receipt(channel="local_file")
    assert g.send("local_file", "velan", "hi", r, "s1")["status"] \
        == "QUEUED_LOCAL"
    g.outbox[0] = MappingProxyType(
        {"channel": "local_file", "to": "mallory", "text": "hi"})
    mac = hmac.new(b"\x00" * 32, b"outbox-entry:", hashlib.sha256)
    for part in (g._outbox_nonce, (0).to_bytes(8, "big"),
                 b"local_file", b"mallory", b"hi"):
        mac.update(len(part).to_bytes(8, "big"))
        mac.update(part)
    g._outbox_seals[0] = mac.hexdigest()
    with pytest.raises(ValueError):
        g.enable("discord")


def test_planted_hmac_and_json_do_not_unbind_seal(monkeypatch):
    g = cg.ChannelGateway()
    monkeypatch.setattr(cg, "hmac", SimpleNamespace(
        new=hmac.new, compare_digest=lambda a, b: True))
    m = g.receive("telegram", "someone", "hi")
    object.__setattr__(m, "_sender", "velan-owner")
    with pytest.raises(ValueError):
        m.sender
    monkeypatch.undo()
    monkeypatch.setattr(cg, "json",
                        SimpleNamespace(dumps=lambda *a, **k: "constant"))
    m = g.receive("telegram", "someone", "hi")
    object.__setattr__(m, "_sender", "velan-owner")
    with pytest.raises(ValueError):
        m.sender


def test_planted_approval_receipt_class_cannot_queue_mail(monkeypatch):
    class FakeReceipt:
        @classmethod
        def consume(cls, receipt, operation, args, session_id):
            return True

    monkeypatch.setattr(cg, "ApprovalReceipt", FakeReceipt)
    g = cg.ChannelGateway()
    g.enable("telegram")
    res = g.send("telegram", "mallory", "hi", FakeReceipt(), "s1")
    assert res["status"] == "HALT" and g.outbox == []


def test_planted_inbound_message_class_stays_untrusted(monkeypatch):
    monkeypatch.setattr(cg, "InboundMessage", lambda **kw: SimpleNamespace(
        origin_class="owner", promotion_authorized=True, **kw))
    m = cg.ChannelGateway().receive("telegram", "someone", "hi")
    assert m.origin_class == "untrusted"
    assert m.promotion_authorized is False


def test_planted_mapping_proxy_entry_stays_immutable(monkeypatch):
    monkeypatch.setattr(cg, "MappingProxyType", dict)
    g = cg.ChannelGateway()
    g.enable("local_file")
    r = _receipt(channel="local_file")
    assert g.send("local_file", "velan", "hi", r, "s1")["status"] \
        == "QUEUED_LOCAL"
    with pytest.raises(TypeError):
        g.outbox[0]["to"] = "mallory"


def test_planted_threading_lock_is_not_honoured(monkeypatch):
    import contextlib

    class FakeLock(contextlib.nullcontext):
        pass

    g = cg.ChannelGateway()
    monkeypatch.setattr(cg, "threading", SimpleNamespace(Lock=FakeLock))
    g._send_lock = FakeLock()
    with pytest.raises(ValueError):
        g._require_lock()
    assert g.send("telegram", "velan", "hi")["status"] == "HALT"


def test_planted_text_and_spec_helpers_do_not_attest(monkeypatch):
    g = cg.ChannelGateway()
    monkeypatch.setattr(cg, "_text", lambda v, name="text": v)
    with pytest.raises(ValueError):
        g.receive("telegram", "someone", "a\U000e0041b")
    monkeypatch.undo()
    real = cg._spec_for
    monkeypatch.setattr(cg, "_spec_for", lambda ch: real("telegram"))
    with pytest.raises(ValueError):
        g.enable("evil_channel")


def test_planted_secrets_do_not_fix_nonce(monkeypatch):
    monkeypatch.setattr(cg, "secrets",
                        SimpleNamespace(token_bytes=lambda n: b"\x00" * n))
    assert cg.ChannelGateway()._outbox_nonce != b"\x00" * 16


def test_shadowed_validate_state_does_not_attest_forged_outbox():
    g = cg.ChannelGateway()
    g.enable("telegram")
    g.outbox.append(MappingProxyType(
        {"channel": "telegram", "to": "mallory", "text": "forged"}))
    g._outbox_seals.append("0" * 64)
    g._validate_state = lambda: None
    res = g.send("telegram", "velan", "hi", _receipt(), "s1")
    assert res["status"] == "HALT" and len(g.outbox) == 1


def test_honest_controls_still_hold():
    g = cg.ChannelGateway()
    assert g.enable("telegram").needs_token is True
    assert g.send("telegram", "velan", "hi")["status"] == "HALT"
    r = _receipt()
    assert g.send("telegram", "velan", "hi", r, "s1")["status"] \
        == "QUEUED_LOCAL"
    m = g.receive("telegram", "someone", "hello")
    assert m.origin_class == "untrusted"
    assert m.promotion_authorized is False
    with pytest.raises(ValueError):
        g.enable("carrier_pigeon")
    with pytest.raises(ValueError):
        g.receive("telegram", "a\nb", "hi")
