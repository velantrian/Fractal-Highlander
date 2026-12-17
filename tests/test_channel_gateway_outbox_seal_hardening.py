"""Outbox seals (2026-12-16 probe): shape-only revalidation attested
a directly appended, never-approved entry as queued history, and
re-running full text checks over every queued message made each
send/enable rescan the whole outbox (~9.4s at the 1000-entry cap
with max-size texts). Entries now carry an index- and gateway-bound
HMAC seal minted only after approval; verification is C-speed
hashing (~39ms at cap in the probe)."""
import time
from types import MappingProxyType

import pytest

from core.channel_gateway import ChannelGateway
from core.gateway import ApprovalReceipt


def _gateway():
    g = ChannelGateway()
    g.enable("telegram")
    return g


def _receipt(text="hi", to="velan"):
    return ApprovalReceipt.issue(
        "send_external", {"channel": "telegram", "to": to, "text": text},
        "s1", "velan")


def _queued(g, text):
    assert g.send("telegram", "velan", text,
                  _receipt(text=text), "s1")["status"] == "QUEUED_LOCAL"


def test_appended_never_approved_entry_halts():
    g = _gateway()
    g.outbox.append(MappingProxyType(
        {"channel": "telegram", "to": "victim", "text": "never approved"}))
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"
    with pytest.raises(ValueError):
        g.enable("discord")


def test_reordered_or_duplicated_entry_halts():
    g = _gateway()
    _queued(g, "one")
    _queued(g, "two")
    g.outbox.reverse()
    g._outbox_seals.reverse()
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"
    g.outbox.reverse()
    g._outbox_seals.reverse()
    g.outbox.append(g.outbox[0])
    g._outbox_seals.append(g._outbox_seals[0])
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"
    g.outbox.pop()
    g._outbox_seals.pop()
    _queued(g, "three")
    assert len(g.outbox) == 3


def test_entry_from_another_gateway_halts():
    g, other = _gateway(), _gateway()
    _queued(other, "hi")
    g.outbox.append(other.outbox[0])
    g._outbox_seals.append(other._outbox_seals[0])
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"


@pytest.mark.parametrize("seals", [None, "x", [123], ["0" * 64]])
def test_mutated_seal_state_halts_not_crashes(seals):
    g = _gateway()
    _queued(g, "hi")
    g._outbox_seals = seals
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"


def test_bare_object_gateway_halts_not_crashes():
    g = object.__new__(ChannelGateway)
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"


def test_full_outbox_revalidation_is_fast():
    # 200 max-size entries: full Python rescans took ~1.6s here in
    # the probe (linear in queued bytes); seal hashing is ~8ms.
    # The bound is deliberately loose for slow CI machines.
    g = _gateway()
    text = ("hello world " * 1667)[:20000]
    for i in range(200):
        g.outbox.append(MappingProxyType(
            {"channel": "telegram", "to": "velan", "text": text}))
        g._outbox_seals.append(g._seal_entry(i, "telegram", "velan", text))
    start = time.perf_counter()
    assert g.send("telegram", "velan", "hi")["status"] == "HALT"
    assert time.perf_counter() - start < 0.5
