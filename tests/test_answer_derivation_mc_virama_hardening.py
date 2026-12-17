"""Mc-virama split words in the literal + derivation verifiers.

The nine Mc viramas / musical stems render as nothing on a Latin or
Cyrillic base, but _strip_invisible did not remove them, so they split
"n<virama>ot" past every qualifier check: a positive claim confirmed
against negated evidence through both verify_against_evidence and
verify_with_derivation, and the same split hid the bound in
"ov<virama>er", the percent in "50<virama>%", and the ambiguous
thousands separator in "1,<virama>000" (total of 1 against 1,000).
Stripping them joins the word the reader sees, exactly like the other
invisible glyphs (2026-12-16).  Visible Mc vowel signs stay legal.
"""

import pytest

from core.derivation_verifier import verify_with_derivation as verify

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_split_negation_in_evidence_abstains(glyph):
    evidence = f"Alpha is n{glyph}ot funded with 100 euros"
    assert not verify(
        "Alpha is funded with 100 euros", evidence).confirmed


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_split_negation_in_claim_abstains(glyph):
    claim = f"Alpha is n{glyph}ot funded with 100 euros"
    assert not verify(
        claim, "Alpha is funded with 100 euros").confirmed


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_split_bound_percent_ambiguous_abstain(glyph):
    assert not verify(
        "Alpha budget is 100 euros",
        f"Alpha budget is ov{glyph}er 100 euros").confirmed
    assert not verify(
        "Alpha share is 50", f"Alpha share is 50{glyph}%").confirmed
    assert not verify(
        "Alpha budget total is 1 euros",
        f"Alpha budget is 1,{glyph}000 euros").confirmed


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_joined_number_word_is_the_seen_word(glyph):
    # Joining is the semantics: "fi<virama>ve" reads as "five".
    assert verify(
        "Alpha count is 5", f"Alpha count is fi{glyph}ve").confirmed
    assert not verify(
        "Alpha count is 6", f"Alpha count is fi{glyph}ve").confirmed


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
    # Visible Mc vowel sign and Cyrillic text stay legal.
    assert verify(
        "Велан живёт в Гамбурге",
        "Велан живёт в Гамбурге").confirmed
    # Keycap sequence (digit + VS + enclosing Me) is still the digit.
    assert verify(
        "Alpha count is 1", "Alpha count is 1\ufe0f\u20e3").confirmed
