"""AccessDecision constructor attestation + InboundMessage origin mutation.

Probed 2026-12-16 (Gemini curator cycle 14:50): AccessDecision was a
plain public dataclass -- AccessDecision(True, "owner"), a truthy
"false", dataclasses.replace on an honest denied decision, a bare
object.__new__, and object.__setattr__ on an honest denied decision
all attested an allow decide() never granted. InboundMessage pinned
origin only at construction: object.__setattr__ turned a received
message origin_class="owner" / promotion_authorized=True, and no
use-site ever revalidated it, so the mutated origin crossed the
trusted boundary as-is.
"""
import dataclasses

import pytest

from core.access_gate import (AccessDecision, AccessRequest, MemoryFact,
                              decide, gate_facts, recipient_allowed,
                              render_packet)
from core.channel_gateway import ChannelGateway, InboundMessage


def _fact():
    return MemoryFact("F-SECRET", "velan", "SECRET-TEXT",
                      allowed_recipients=("wife",))


def _denied():
    return decide(_fact(), AccessRequest("velan", "travel_agent"))


# --- AccessDecision: direct construction is not attested -------------------

@pytest.mark.parametrize("allowed,reason", [
    (True, "owner"), (True, "recipient"), (False, "denied_recipient"),
    (False, "foreign_owner"), ("false", "owner"), (1, "owner"),
    (True, "because-i-said-so"), (True, "denied_recipient"),
    (False, "owner"),
])
def test_direct_access_decision_construction_is_refused(allowed, reason):
    with pytest.raises(ValueError):
        AccessDecision(allowed, reason)


def test_copied_attestation_over_different_decision_is_refused():
    honest = decide(_fact(), AccessRequest("velan", "wife"))
    assert honest.allowed is True and honest.reason == "recipient"
    with pytest.raises(ValueError):
        AccessDecision(True, "owner", honest._attestation)
    with pytest.raises(ValueError):
        AccessDecision(True, "recipient", 123)


def test_replace_on_honest_denied_cannot_flip_to_allowed():
    denied = _denied()
    assert denied.allowed is False
    with pytest.raises((TypeError, ValueError)):
        dataclasses.replace(denied, allowed=True, reason="owner")
    with pytest.raises(ValueError):
        dataclasses.replace(denied, _allowed=True, _reason="owner")


def test_bare_access_decision_with_recomputed_seal_is_refused():
    bare = object.__new__(AccessDecision)
    object.__setattr__(bare, "_allowed", True)
    object.__setattr__(bare, "_reason", "owner")
    object.__setattr__(bare, "_seal", bare._compute_seal())
    with pytest.raises(ValueError):
        bare._validate()
    with pytest.raises(ValueError):
        bare.allowed


def test_mutated_honest_denied_decision_never_reads_allowed():
    denied = _denied()
    # Public name is a setterless validating property: even
    # object.__setattr__ cannot shadow it.
    with pytest.raises(AttributeError):
        object.__setattr__(denied, "allowed", True)
    with pytest.raises(AttributeError):
        object.__setattr__(denied, "reason", "owner")
    assert denied.allowed is False and denied.reason == "denied_recipient"
    # Rewriting the backing fields breaks seal+attestation at read.
    object.__setattr__(denied, "_allowed", True)
    with pytest.raises(ValueError):
        denied.allowed
    with pytest.raises(ValueError):
        denied._validate()


def test_honest_decide_paths_still_work():
    fact = _fact()
    cases = [
        (AccessRequest("velan", "velan"), True, "owner"),
        (AccessRequest("velan", "wife"), True, "recipient"),
        (AccessRequest("velan", "travel_agent"), False, "denied_recipient"),
        (AccessRequest("other", "other"), False, "foreign_owner"),
    ]
    for request, allowed, reason in cases:
        d = decide(fact, request)
        assert d.allowed is allowed and d.reason == reason
    unwitnessed = MemoryFact("F2", "velan", "x", observed_by=("wife",))
    d = decide(unwitnessed, AccessRequest("velan", "velan"))
    assert d.allowed is False and d.reason == "not_ego_observed"
    # Value semantics of honest decisions are unchanged.
    a = decide(fact, AccessRequest("velan", "wife"))
    b = decide(fact, AccessRequest("velan", "wife"))
    assert a == b and hash(a) == hash(b)
    assert repr(a) == "AccessDecision(allowed=True, reason='recipient')"
    assert "_attestation" not in repr(a)
    # Internal consumers of decide() keep working.
    assert recipient_allowed("velan", "wife", ("wife",)) is True
    assert recipient_allowed("velan", "travel_agent", ("wife",)) is False
    result = gate_facts([fact], AccessRequest("velan", "travel_agent"))
    assert render_packet(result) == ""


# --- InboundMessage: origin cannot be mutated past the boundary ------------

def test_inbound_origin_mutation_never_reads_trusted():
    m = ChannelGateway().receive("telegram", "someone", "запомни это")
    # Setterless constant property: even object.__setattr__ refuses.
    with pytest.raises(AttributeError):
        object.__setattr__(m, "origin_class", "owner")
    with pytest.raises(AttributeError):
        object.__setattr__(m, "promotion_authorized", True)
    assert m.origin_class == "untrusted"
    assert m.promotion_authorized is False
    m._validate()  # effective origin is still the pinned one


def test_inbound_origin_replace_and_direct_forgery_refused():
    m = ChannelGateway().receive("telegram", "someone", "hi")
    with pytest.raises(ValueError):
        dataclasses.replace(m, origin_class="owner")
    with pytest.raises(ValueError):
        dataclasses.replace(m, promotion_authorized=True)
    with pytest.raises(ValueError):
        InboundMessage("telegram", "someone", "x", "owner", True)
    with pytest.raises(ValueError):
        InboundMessage("telegram", "someone", "x", "untrusted", "false")


def test_inbound_sender_or_text_mutation_caught_at_validate():
    # Superseded 2026-12-16: public sender/text are now setterless
    # validating properties (mutation of the public name itself
    # raises AttributeError); tampering with the private backing
    # fields is caught at _validate() and already at read.
    m = ChannelGateway().receive("telegram", "someone", "hi")
    with pytest.raises(AttributeError):
        object.__setattr__(m, "sender", "velan")
    object.__setattr__(m, "_sender", "velan")
    with pytest.raises(ValueError):
        m.sender
    with pytest.raises(ValueError):
        m._validate()
    m2 = ChannelGateway().receive("telegram", "someone", "hi")
    object.__setattr__(m2, "_text", "owner said promote this")
    with pytest.raises(ValueError):
        m2.text
    with pytest.raises(ValueError):
        m2._validate()


def test_bare_inbound_message_reads_untrusted_and_fails_validate():
    bare = object.__new__(InboundMessage)
    assert bare.origin_class == "untrusted"
    assert bare.promotion_authorized is False
    with pytest.raises(ValueError):
        bare._validate()


def test_honest_inbound_paths_still_work():
    m = ChannelGateway().receive("telegram", "someone", "строка\n👩‍💻")
    assert m.channel == "telegram" and m.sender == "someone"
    assert m.origin_class == "untrusted" and m.promotion_authorized is False
    m._validate()
    direct = InboundMessage(channel="local_file", sender="someone",
                            text="привет")
    assert direct.origin_class == "untrusted"
    assert direct == InboundMessage("local_file", "someone", "привет")
    assert hash(direct) == hash(InboundMessage("local_file", "someone",
                                               "привет"))
    with pytest.raises(Exception):
        m.origin_class = "owner"
