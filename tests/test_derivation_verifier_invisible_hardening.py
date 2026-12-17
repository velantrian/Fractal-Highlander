"""Derivation verifier: invisible glyphs must not hide qualifiers.

Blank/private-use/noncharacter/format/enclosing glyphs render as
nothing, so "n<blank>ot" reads as the negation "not" while tokenising
as "n"/"ot" -- the qualifier signature missed it and a positive claim
confirmed against negated evidence.  The same split hid the bound in
"ov<blank>er", the percent in "50<blank>%", and the ambiguous
thousands separator in "1,<blank>000" (total of 1 confirmed against
1,000).  Normalisation now strips invisibles exactly like the literal
verifier, joining the word the reader sees (2026-12-15).
"""

import pytest

from core.derivation_verifier import verify_with_derivation as verify

INVISIBLES = [
    "\u2800",       # braille blank
    "\ue000",       # private use (Co)
    "\ufdd0",       # noncharacter (Cn)
    "\ufffc",       # object replacement
    "\u3164",       # Hangul filler
    "\u200b",       # zero-width space (Cf)
    "\u202e",       # bidi override (Cf)
    "\ufe0f",       # variation selector
    "\u20dd",       # enclosing circle (Me)
    "\U000e0041",   # tag character (astral Cf)
]


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_invisible_split_negation_in_evidence_abstains(glyph):
    evidence = f"Alpha is n{glyph}ot funded with 100 euros"
    assert not verify(
        "Alpha is funded with 100 euros", evidence).confirmed


@pytest.mark.parametrize("glyph", INVISIBLES)
def test_invisible_split_negation_in_claim_abstains(glyph):
    claim = f"Alpha is n{glyph}ot funded with 100 euros"
    assert not verify(
        claim, "Alpha is funded with 100 euros").confirmed


def test_invisible_split_bound_and_percent_abstain():
    assert not verify(
        "Alpha budget is 100 euros",
        "Alpha budget is ov\u2800er 100 euros").confirmed
    assert not verify(
        "Alpha share is 50", "Alpha share is 50\u2800%").confirmed


def test_invisible_split_ambiguous_number_abstains():
    assert not verify(
        "Alpha budget total is 1 euros",
        "Alpha budget is 1,\u2800000 euros").confirmed


def test_invisible_only_claim_abstains():
    assert not verify(
        "\u2800", "Alpha is funded with 100 euros").confirmed


def test_honest_text_still_confirms():
    assert verify(
        "Alpha is funded with 100 euros",
        "Alpha is funded with 100 euros").confirmed
    assert verify(
        "Alpha is not funded with 100 euros",
        "Alpha is not funded with 100 euros").confirmed
    assert verify(
        "Alpha total is 110 euros",
        "Alpha first 100 euros. Alpha second 10 euros.").confirmed
    # Keycap sequence (digit + VS + enclosing Me) is still the digit.
    assert verify(
        "Alpha count is 1", "Alpha count is 1\ufe0f\u20e3").confirmed
