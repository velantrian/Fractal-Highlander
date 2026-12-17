"""Long-token speed hardening for core/answer_verifier.py (2026-12-16).

_NUMERIC_GLYPH was ``\\w*<glyph>\\w*`` with no token anchor: on a
100k-digit claim the regex engine retried the greedy ``\\w*`` at every
position inside the digit run, so the existing huge-digit abstention
test hung for minutes instead of raising "too long" at once.  The
full contract suite stalled at that test (~11%).  Anchoring the match
to a token start keeps the whole glued token as the claim while
making the scan linear.
"""

import pytest

from core.answer_verifier import extract_claims, verify_against_evidence


def test_huge_digit_claim_abstains_fast():
    answer = "Ответов " + "9" * 100000 + "."
    with pytest.raises(ValueError, match="too long"):
        verify_against_evidence(answer, answer.lower())


def test_long_numeric_glyph_token_stays_whole_claim():
    token = "9" * 100000 + "½"
    assert extract_claims(f"Доля {token}.") == (token,)
    with pytest.raises(ValueError, match="too long"):
        verify_against_evidence(f"Доля {token}.", f"Доля {token}.")


def test_short_numeric_glyph_tokens_still_extract():
    assert extract_claims("Доля ½, глава Ⅻ, H₂O.") == ("½", "Ⅻ", "H₂O")
