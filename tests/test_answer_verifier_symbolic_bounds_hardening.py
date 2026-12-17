"""Symbolic/phrase bound hardening for core/answer_verifier.py (2026-12-16).

"<450", ">450", "≤450", "≥450", "~450", "≈450", "±450", "<=450",
">=450" and "450+" all confirmed a plain exact "450" claim: the
tokeniser dropped the bound glyph while its word synonyms ("less",
"more", "maximum", "approx") already bounded.  Phrase bounds "in the
region of 450", "on the order of 450", "down to 450", "450 or so"
and "в пределах 450" confirmed it too.  The same bound on both sides
must still confirm, and arithmetic "450 + 10" must stay arithmetic.
"""

import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence

PLAIN = "Total is 450 answers."
PLAIN_RU = "Всего 450 ответов."


@pytest.mark.parametrize("evidence", [
    "Total is <450 answers.",
    "Total is < 450 answers.",
    "Total is >450 answers.",
    "Total is <=450 answers.",
    "Total is >=450 answers.",
    "Total is \u2264450 answers.",
    "Total is \u2265450 answers.",
    "Total is \u2272450 answers.",
    "Total is \u2273450 answers.",
    "Total is \u226a450 answers.",
    "Total is \u226b450 answers.",
    "Total is ~450 answers.",
    "Total is ~ 450 answers.",
    "Total is \u2248450 answers.",
    "Total is \u00b1450 answers.",
    "Total is 450+ answers.",
    "Total is 450 + answers.",
    "Total is in the region of 450 answers.",
    "Total is on the order of 450 answers.",
    "Total is down to 450 answers.",
    "Total is 450 or so answers.",
    "Total is within 450 answers.",
])
def test_bounded_evidence_does_not_confirm_plain(evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(PLAIN, evidence)


@pytest.mark.parametrize("evidence", [
    "Всего 450+ ответов.",
    "Всего ~450 ответов.",
    "Всего <450 ответов.",
    "Всего >450 ответов.",
    "Всего \u2264450 ответов.",
    "Всего в пределах 450 ответов.",
])
def test_bounded_ru_evidence_does_not_confirm_plain(evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(PLAIN_RU, evidence)


@pytest.mark.parametrize("text", [
    "Total is <450 answers.",
    "Total is ~450 answers.",
    "Total is 450+ answers.",
    "Total is down to 450 answers.",
    "Total is 450 or so answers.",
    "Total is in the region of 450 answers.",
])
def test_same_bound_on_both_sides_still_confirms(text):
    status, _, _ = verify_against_evidence(text, text)
    assert status is AnswerStatus.CONFIRMED


def test_bounded_answer_not_confirmed_by_plain_evidence():
    with pytest.raises(ValueError):
        verify_against_evidence("Total is <450 answers.", PLAIN)


def test_flipped_symbol_does_not_confirm():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Total is <450 answers.", "Total is >450 answers.")


def test_arithmetic_plus_stays_arithmetic():
    text = "Total is 450 + 10 answers."
    status, _, _ = verify_against_evidence(text, text)
    assert status is AnswerStatus.CONFIRMED


def test_plain_still_confirms():
    status, _, _ = verify_against_evidence(PLAIN, PLAIN)
    assert status is AnswerStatus.CONFIRMED
    status, _, _ = verify_against_evidence(PLAIN_RU, PLAIN_RU)
    assert status is AnswerStatus.CONFIRMED
