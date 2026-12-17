"""Seal-order hardening: shape/bounds refuse before any hashing.

Probed 2026-12-17: GateResult._validate and AccessRequest._validate
computed the seal first, so a tampered 20x8 MB denied_ids (or a
200k allowed tuple, or an unbounded fact text/requester) was fully
JSON-encoded and SHA-256-hashed before refusal (~1.3 s), exactly
what MemoryFact._validate already avoided. The public ``what``
label was interpolated raw: a hostile label escaped via __format__
(KeyboardInterrupt carrying a secret) and a huge label inflated
the refusal message unboundedly.
"""
from __future__ import annotations

import time

import pytest

from core.access_gate import (AccessRequest, MemoryFact, decide, gate_facts,
                              render_packet, validate_people,
                              validate_plain_id)

BIG = "x" * 2_000_000
SECRET = "SECRET-SEAL-ORDER"


def _fact() -> MemoryFact:
    return MemoryFact("F1", "owner", "hello world", ("wife",), ("owner",))


def _refuses_fast(fn) -> None:
    start = time.perf_counter()
    with pytest.raises(ValueError, match="access_gate:"):
        fn()
    # Bounds-first refusal is sub-millisecond; hashing even one
    # 2 MB payload into a seal is measurably slower. Generous cap
    # keeps this stable on a loaded sandbox.
    assert time.perf_counter() - start < 0.5


def test_tampered_big_fact_text_refused_by_bounds_not_hashing():
    fact = _fact()
    result = gate_facts([fact], AccessRequest("owner", "wife"))
    object.__setattr__(fact, "text", BIG)
    _refuses_fast(lambda: render_packet(result))


def test_tampered_big_denied_ids_refused_by_bounds_not_hashing():
    result = gate_facts([_fact()], AccessRequest("owner", "mallory"))
    object.__setattr__(result, "denied_ids", tuple(BIG for _ in range(20)))
    _refuses_fast(lambda: render_packet(result))


def test_tampered_oversize_allowed_refused_by_bounds_not_hashing():
    fact = _fact()
    result = gate_facts([fact], AccessRequest("owner", "mallory"))
    object.__setattr__(result, "allowed", tuple(fact for _ in range(200_000)))
    _refuses_fast(lambda: render_packet(result))


def test_tampered_big_requester_refused_by_bounds_not_hashing():
    request = AccessRequest("owner", "mallory")
    object.__setattr__(request, "requester_id", BIG)
    _refuses_fast(lambda: decide(_fact(), request))


def test_tampered_valid_shape_still_refused_by_seal():
    # Shape-first must not re-bless: a swapped-in well-shaped
    # requester / denied id still fails the seal/attestation.
    request = AccessRequest("owner", "mallory")
    object.__setattr__(request, "requester_id", "wife")
    with pytest.raises(ValueError, match="tampered"):
        decide(_fact(), request)
    result = gate_facts([_fact()], AccessRequest("owner", "mallory"))
    object.__setattr__(result, "denied_ids", ("F9",))
    with pytest.raises(ValueError, match="tampered"):
        render_packet(result)


class _EvilLabel:
    def __format__(self, spec):
        raise KeyboardInterrupt(SECRET)

    __str__ = __format__


@pytest.mark.parametrize("label", [_EvilLabel(), "y" * 100_000, None, 42,
                                   "bad\nlabel", "метка"])
def test_hostile_what_label_never_rendered(label):
    with pytest.raises(ValueError) as excinfo:
        validate_plain_id("bad id!", label)
    assert SECRET not in str(excinfo.value)
    assert len(str(excinfo.value)) < 300
    with pytest.raises(ValueError) as excinfo:
        validate_people(("bad id!",), label)
    assert SECRET not in str(excinfo.value)
    assert len(str(excinfo.value)) < 300


def test_honest_label_and_paths_unchanged():
    with pytest.raises(ValueError, match="owner_id"):
        validate_plain_id("bad id!", "owner_id")
    fact = _fact()
    packet = render_packet(gate_facts([fact], AccessRequest("owner", "wife")))
    assert "hello world" in packet
    assert decide(fact, AccessRequest("owner", "mallory")).allowed is False
    assert decide(fact, AccessRequest("owner", "wife")).allowed is True
