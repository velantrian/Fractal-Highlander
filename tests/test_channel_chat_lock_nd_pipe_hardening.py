"""ChannelGateway.send TOCTOU + chat_persistence Nd/pipe twins.

Probed 2026-12-16: ChannelGateway.send validated state, checked the
1000-entry outbox cap, consumed the receipt and appended entry+seal
with no lock, so parallel sends could all pass the cap check before
any appended (outbox over bound) and interleave append/seal so seals
no longer matched their entries. The whole validate -> cap-check ->
consume -> append entry/seal sequence now runs under one per-gateway
lock; a missing/forged lock halts instead of queueing.

chat_persistence._require_id had not connected the central registries
(core.text_utils) that gateway/identity/authorship already use:
non-ASCII Nd digits ("turn\\u0661" beside "turn1") and
IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES ("a\\u00a6b" beside honest "a|b")
were accepted verbatim and _identity_key never saw the twin, so twin
turn uuids / user / conversation spellings attested as different.
Fix is refusal at the entrance, never canonicalisation onto the
honest spelling; _identity_key additionally folds both classes so a
legacy stored twin collides with the honest spelling instead of
sitting beside it. Honest "a|b", "café", "Велан", "$100", "turn1"
stay legal.
"""
import asyncio
import threading
from types import MappingProxyType

import pytest

from core import chat_persistence as cp
from core.channel_gateway import ChannelGateway
from core.gateway import ApprovalReceipt
from core.text_utils import IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES

GLYPHS = sorted(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)
assert len(GLYPHS) == 13

# NFKC-stable non-ASCII decimal digits across scripts; each parses as
# ASCII "1" (same sample as the identity/config pipe-Nd test).
ND_ONES = ["\u0661", "\u06f1", "\u0967", "\u09e7", "\u0a67", "\u0e51",
           "\u1041", "\u17e1", "\u1811", "\u19d1", "\u1c51"]


# --- ChannelGateway.send lock -------------------------------------------

def _gateway():
    g = ChannelGateway()
    g.enable("telegram")
    return g


def _receipt(text="hi", to="velan"):
    return ApprovalReceipt.issue(
        "send_external", {"channel": "telegram", "to": to, "text": text},
        "s1", "velan")


def _fill(g, count):
    for i in range(count):
        text = f"m{i}"
        g.outbox.append(MappingProxyType(
            {"channel": "telegram", "to": "velan", "text": text}))
        g._outbox_seals.append(g._seal_entry(i, "telegram", "velan", text))


def test_parallel_sends_cannot_breach_outbox_cap(monkeypatch):
    g = _gateway()
    _fill(g, 999)
    real_consume = ApprovalReceipt.consume
    barrier = threading.Barrier(8)

    def slow_consume(self, operation, args, session_id, now=None):
        # Hold every sender between cap-check and append: without a
        # lock all eight pass the 999 < 1000 check before any of
        # them appends. With the lock only one reaches consume; the
        # barrier times out broken and the rest halt outbox_full.
        try:
            barrier.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass
        return real_consume(self, operation, args, session_id, now)

    monkeypatch.setattr(ApprovalReceipt, "consume", slow_consume)
    results = []

    def send(i):
        results.append(g.send("telegram", "velan", f"burst{i}",
                              _receipt(text=f"burst{i}"), "s1"))

    threads = [threading.Thread(target=send, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    queued = [r for r in results if r["status"] == "QUEUED_LOCAL"]
    halted = [r for r in results if r["status"] == "HALT"]
    assert len(queued) == 1
    assert len(halted) == 7
    assert all(r["reason"] == "outbox_full" for r in halted)
    assert len(g.outbox) == 1000
    assert len(g._outbox_seals) == 1000
    # Seals still attest their entries: state revalidation passes
    # (enable raises on unattested state) and a further send halts
    # for the cap, not for invalid state.
    g.enable("discord")
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1") == {"status": "HALT",
                                         "reason": "outbox_full"}


def test_second_send_waits_while_first_consumes(monkeypatch):
    g = _gateway()
    real_consume = ApprovalReceipt.consume
    entered = threading.Event()
    release = threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def blocking_consume(self, operation, args, session_id, now=None):
        with calls_lock:
            calls.append(1)
            first_caller = len(calls) == 1
        if first_caller:
            entered.set()
            release.wait(timeout=5)
        return real_consume(self, operation, args, session_id, now)

    monkeypatch.setattr(ApprovalReceipt, "consume", blocking_consume)
    results = {}
    first = threading.Thread(
        target=lambda: results.__setitem__(
            "first", g.send("telegram", "velan", "one",
                            _receipt(text="one"), "s1")))
    first.start()
    assert entered.wait(timeout=5)
    second = threading.Thread(
        target=lambda: results.__setitem__(
            "second", g.send("telegram", "velan", "two",
                             _receipt(text="two"), "s1")))
    second.start()
    second.join(timeout=0.5)
    # While the first send is between validate and append, the
    # second must not complete (or even validate/consume) beside it.
    assert second.is_alive()
    assert "second" not in results
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert results["first"]["status"] == "QUEUED_LOCAL"
    assert results["second"]["status"] == "QUEUED_LOCAL"
    assert [e["text"] for e in g.outbox] == ["one", "two"]
    g.enable("discord")  # seals attest entries in order


def test_parallel_sends_keep_entry_seal_pairing():
    g = _gateway()
    results = []

    def send(i):
        results.append(g.send("telegram", "velan", f"t{i}",
                              _receipt(text=f"t{i}"), "s1"))

    threads = [threading.Thread(target=send, args=(i,)) for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert all(r["status"] == "QUEUED_LOCAL" for r in results)
    assert len(g.outbox) == 32
    assert len(g._outbox_seals) == 32
    g.enable("discord")  # every seal matches its entry at its index


@pytest.mark.parametrize("lock", [None, "x", object()])
def test_missing_or_forged_lock_halts_not_queues(lock):
    g = _gateway()
    g._send_lock = lock
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"
    assert g.outbox == []


def test_bare_object_gateway_halts_not_crashes():
    g = object.__new__(ChannelGateway)
    assert g.send("telegram", "velan", "hi",
                  _receipt(), "s1")["status"] == "HALT"


# --- chat_persistence Nd / pipe-backslash twins -------------------------

@pytest.mark.parametrize("glyph", GLYPHS)
def test_require_id_refuses_pipe_backslash_lookalike(glyph):
    with pytest.raises(ValueError):
        cp._require_id(f"a{glyph}b", "user_id")


@pytest.mark.parametrize("digit", ND_ONES)
def test_require_id_refuses_non_ascii_decimal_digit(digit):
    with pytest.raises(ValueError):
        cp._require_id(f"turn{digit}", "turn uuid")


@pytest.mark.parametrize("honest", ["a|b", "café", "Велан", "$100",
                                    "turn1", "velan|x", "personal-1"])
def test_require_id_keeps_honest_spellings(honest):
    assert cp._require_id(honest, "user_id") == honest


def test_identity_key_folds_legacy_nd_and_pipe_twins():
    assert cp._identity_key("turn1") == cp._identity_key("turn\u0661")
    assert cp._identity_key("a|b") == cp._identity_key("a\u00a6b")
    for glyph in GLYPHS:
        assert cp._identity_key(f"a{glyph}b") == cp._identity_key("a|b")
    for digit in ND_ONES:
        assert cp._identity_key(f"turn{digit}") == cp._identity_key("turn1")
    # Folding must not merge genuinely different ids.
    assert cp._identity_key("turn1") != cp._identity_key("turn2")
    assert cp._identity_key("a|b") != cp._identity_key("a|c")
    assert cp._identity_key("café") != cp._identity_key("cafe")


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("bad", ["a\u00a6b", "turn\u0661"])
def test_allocate_refuses_twin_before_any_query(bad):
    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, bad, "conv"))
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, "velan", bad))
    assert g.driver.calls == []


def test_allocate_skeleton_key_collides_with_legacy_twin():
    g = _G([{"turn_index": 1}])
    assert run(cp.allocate_turn_index(g, "a|b", "turn1")) == 1
    skeleton_key = g.driver.calls[-1][1]["skeleton_key"]
    legacy = cp._identity_key("a\u00a6b") + "\x00" \
        + cp._identity_key("turn\u0661")
    assert skeleton_key == legacy


@pytest.mark.parametrize("pair", [["turn1", "turn\u0661"],
                                  ["a|b", "a\u00a6b"]])
def test_mark_turns_twin_pair_not_attested_as_distinct(pair):
    g = _G([{"updated": 2}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(
            g, turn_uuids=pair, summary_uuid="summary1"))
    assert g.driver.calls == []


@pytest.mark.parametrize("uuids", [["turn1", "turn\u0661"],
                                   ["a|b", "a\u00a6b"]])
def test_window_twin_uuids_do_not_certify_complete(uuids):
    records = [{"uuid": uuid, "content": f"c{i}", "turn_index": i + 1}
               for i, uuid in enumerate(uuids)]
    g = _G(records)
    turns = run(cp.fetch_persisted_turn_window(
        g, user_id="velan", conversation_id="conv",
        end_turn_index=2, window_size=2, wait_timeout=0))
    assert len(turns) < 2
