"""Bound-phrase hardening for core/answer_verifier.py (2026-12-16).

"Fewer than 450", "in excess of 450", "shy of 450", "circa 450",
"max. of 450", "exceeding/surpassing 450", "beneath 450" and
"upwards/downwards of 450" all confirmed a plain "450" claim: the
bound word was missing from _BOUNDS while its synonyms ("less",
"more", "about", "maximum") already bounded.  A combining solidus
overlay ("n\\u0338ot 450") likewise hid a negation from the
tokeniser while the reader saw it struck through.
"""

import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence

PLAIN = "Total is 450 answers."


@pytest.mark.parametrize("evidence", [
    "Total is fewer than 450 answers.",
    "Total is in excess of 450 answers.",
    "Total is shy of 450 answers.",
    "Total is circa 450 answers.",
    "Total is approx. 450 answers.",
    "Total is approximately 450 answers.",
    "Total is roughly 450 answers.",
    "Total is a max. of 450 answers.",
    "Total is a min. of 450 answers.",
    "Total is exceeding 450 answers.",
    "Total exceeds 450 answers.",
    "Total is surpassing 450 answers.",
    "Total is beneath 450 answers.",
    "Total is upwards of 450 answers.",
    "Total is downwards of 450 answers.",
    "Total is ca. 450 answers.",
    "Всего ок. 450 ответов.",
    "Всего макс. 450 ответов.",
    "Всего порядка 450 ответов.",
    "Число превышает 450 ответов.",
    "Total is n\u0338ot 450 answers.",
    "Total is n\u20e5ot 450 answers.",
])
def test_bounded_or_struck_evidence_does_not_confirm_plain(evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(PLAIN, evidence)


@pytest.mark.parametrize("text", [
    "Total is fewer than 450 answers.",
    "Total is circa 450 answers.",
    "Total is exceeding 450 answers.",
    "Total is a max. of 450 answers.",
])
def test_same_bound_on_both_sides_still_confirms(text):
    status, _, _ = verify_against_evidence(text, text)
    assert status is AnswerStatus.CONFIRMED


def test_plain_still_confirms():
    status, _, _ = verify_against_evidence(PLAIN, PLAIN)
    assert status is AnswerStatus.CONFIRMED
