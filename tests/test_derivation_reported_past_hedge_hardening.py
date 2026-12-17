"""Reported/past hedges must not carry a plain present claim.

The literal verifier learned reported/outdated labels 2026-12-16, but
the derivation paraphrase signature did not: "Reportedly the bridge is
open with 5 lanes" / "The bridge was open with 5 lanes" confirmed the
plain present claim via anchored_paraphrase.
"""
import pytest

from core.derivation_verifier import verify_with_derivation as v


@pytest.mark.parametrize("claim,evidence", [
    ("The bridge is open with 5 lanes.",
     "Reportedly the bridge is open with 5 lanes."),
    ("The bridge is open with 5 lanes.",
     "The bridge was open with 5 lanes."),
    ("Мост открыт, полос 5.", "Якобы мост открыт, полос 5."),
    ("Мост открыт, полос 5.", "Мост был открыт, полос 5."),
    ("Anna has 5 cats.", "Anna allegedly has 5 cats."),
    ("Anna has 5 cats.", "Anna used to have 5 cats."),
    ("Anna has 5 cats.", "Anna had 5 cats."),
    ("The bridge was open with 5 lanes.",
     "The bridge is open with 5 lanes."),
    ("Reportedly the bridge is open with 5 lanes.",
     "The bridge is open with 5 lanes."),
])
def test_hedge_mismatch_abstains(claim, evidence):
    assert not v(claim, evidence).confirmed


@pytest.mark.parametrize("claim,evidence", [
    ("Anna has 5 cats.", "Anna has 5 cats."),
    ("The bridge was open with 5 lanes.",
     "The bridge was open with 5 lanes."),
    ("Reportedly the bridge is open with 5 lanes.",
     "Reportedly the bridge is open with 5 lanes."),
])
def test_same_hedge_still_confirms(claim, evidence):
    assert v(claim, evidence).confirmed
