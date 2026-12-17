"""MemoryFact text re-validation and __post_init__ re-blessing.

Probed 2026-12-17: the fact seal is not secret, yet _validate only
re-checked ids/audience -- a tampered-and-resealed invisible, empty,
punctuation-only or 500k-char text was decided allowed and rendered.
And MemoryFact.__post_init__ overwrote a stale seal unconditionally
(unlike AccessRequest/GateResult), so swapping in a new recipient and
re-running __post_init__ re-blessed the tampered audience.
"""
import pytest

from core.access_gate import (AccessRequest, MemoryFact, decide,
                              gate_facts, render_packet)

REQ = AccessRequest("owner", "wife")


def _fact():
    return MemoryFact("f1", "owner", "hello", ("wife",), ("owner",))


@pytest.mark.parametrize("text", ["\u200b\u200b", "x" * 500_000, "",
                                  "...", "   ", "\x00"])
def test_resealed_invalid_text_refused(text):
    fact = _fact()
    object.__setattr__(fact, "text", text)
    object.__setattr__(fact, "_seal", fact._compute_seal())
    with pytest.raises(ValueError):
        decide(fact, REQ)
    with pytest.raises(ValueError):
        render_packet(gate_facts([fact], REQ))


def test_post_init_does_not_rebless_tampered_audience():
    fact = MemoryFact("f1", "owner", "hello", (), ("owner",))
    object.__setattr__(fact, "allowed_recipients", ("mallory",))
    with pytest.raises(ValueError):
        fact.__post_init__()
    with pytest.raises(ValueError):
        decide(fact, AccessRequest("owner", "mallory"))


@pytest.mark.parametrize("bad", [[], {}, 7, None])
def test_non_str_text_refused_cleanly(bad):
    fact = _fact()
    object.__setattr__(fact, "text", bad)
    with pytest.raises(ValueError):
        decide(fact, REQ)


def test_bare_forged_fact_refused_cleanly():
    fact = object.__new__(MemoryFact)
    with pytest.raises(ValueError):
        fact._validate()


def test_honest_fact_still_gated_and_rendered():
    fact = _fact()
    fact.__post_init__()  # honest re-run: seal matches, no refusal
    assert decide(fact, REQ).allowed
    assert not decide(fact, AccessRequest("owner", "mallory")).allowed
    assert render_packet(gate_facts([fact], REQ)) == '[f1] "hello"'
