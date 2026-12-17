"""Hostile outbox keys / receipt __dict__ must not break HALT (2026-12-17).

set(entry) hashed caller keys: an armed str-subclass key raised
KeyboardInterrupt(secret) verbatim out of send() and enable(), a benign
subclass key attested as the honest spelling, and a dict-subclass
receipt __dict__ raised SystemExit(secret) from __contains__.
"""
from types import MappingProxyType

import pytest

from core.channel_gateway import ChannelGateway
from core.gateway import ApprovalReceipt

SECRET = "SECRET-XYZ"


class _ArmedKey(str):
    armed = False

    def __hash__(self):
        if _ArmedKey.armed:
            raise KeyboardInterrupt(SECRET)
        return str.__hash__(self)

    def __eq__(self, other):
        if _ArmedKey.armed:
            raise KeyboardInterrupt(SECRET)
        return str.__eq__(self, other)


def _gateway_with_entry(entry):
    g = ChannelGateway()
    g.enable("local_file")
    g.outbox.append(entry)
    g._outbox_seals.append("x" * 64)
    return g


def test_armed_outbox_key_halts_send_without_secret():
    entry = MappingProxyType(
        {_ArmedKey("channel"): "local_file", "to": "bob", "text": "hi"})
    g = _gateway_with_entry(entry)
    _ArmedKey.armed = True
    try:
        assert g.send("local_file", "bob", "hi") == {
            "status": "HALT", "reason": "invalid_request"}
        with pytest.raises(ValueError) as exc:
            g.enable("irc")
        assert SECRET not in str(exc.value)
    finally:
        _ArmedKey.armed = False


def test_subclass_outbox_keys_are_not_the_honest_spelling():
    class K(str):
        pass

    g = ChannelGateway()
    g.enable("local_file")
    g.outbox.append(MappingProxyType(
        {K("channel"): "local_file", K("to"): "bob", K("text"): "hi"}))
    g._outbox_seals.append(g._seal_entry(0, "local_file", "bob", "hi"))
    assert g.send("local_file", "bob", "hi") == {
        "status": "HALT", "reason": "invalid_request"}


def test_hostile_receipt_dict_halts_without_secret():
    class EvilDict(dict):
        def __contains__(self, key):
            raise SystemExit(SECRET)

    receipt = ApprovalReceipt.issue(
        "send_external",
        {"channel": "local_file", "to": "bob", "text": "hi"},
        "s1", "velan")
    object.__setattr__(receipt, "__dict__", EvilDict(receipt.__dict__))
    g = ChannelGateway()
    g.enable("local_file")
    assert g.send("local_file", "bob", "hi", receipt, "s1") == {
        "status": "HALT", "reason": "approval_required"}
    assert g.outbox == []


def test_shadowed_consume_still_halts():
    receipt = ApprovalReceipt.issue(
        "send_external",
        {"channel": "local_file", "to": "bob", "text": "hi"},
        "s1", "velan")
    object.__setattr__(receipt, "consume", lambda *a: True)
    g = ChannelGateway()
    g.enable("local_file")
    assert g.send("local_file", "bob", "hi", receipt, "s1")["status"] == "HALT"
    assert g.outbox == []


def test_honest_send_still_queues_and_replay_halts():
    g = ChannelGateway()
    g.enable("local_file")
    receipt = ApprovalReceipt.issue(
        "send_external",
        {"channel": "local_file", "to": "bob", "text": "hi"},
        "s1", "velan")
    assert g.send("local_file", "bob", "hi", receipt, "s1") == {
        "status": "QUEUED_LOCAL", "channel": "local_file"}
    assert g.send("local_file", "bob", "hi", receipt, "s1")["status"] == "HALT"
    assert len(g.outbox) == 1
