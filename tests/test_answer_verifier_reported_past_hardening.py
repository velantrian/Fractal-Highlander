"""Reported/past hardening for core/answer_verifier.py (2026-12-16).

Evidential hedges ("reportedly/allegedly/якобы 450", "unconfirmed
450", attribution "said/claimed to be 450") and past copula
("was/было 450", "used to be 450") all confirmed a plain present
"450" claim: the numeric path ignored the extra words while rumour
and outdated markers already qualified.  The denial prefix "слух*"
was also dead -- its first letter "с" was missing from the
first-letter gate in _sentence_labels, so "по слухам" never negated.
"""

import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence

PLAIN = "Total is 450 answers."
PLAIN_RU = "Всего 450 ответов."


@pytest.mark.parametrize("evidence", [
    "Total is reportedly 450 answers.",
    "Total is allegedly 450 answers.",
    "Total is supposedly 450 answers.",
    "Total is apparently 450 answers.",
    "Total is ostensibly 450 answers.",
    "Total is purportedly 450 answers.",
    "Reportedly, total is 450 answers.",
    "Total is said to be 450 answers.",
    "Total is claimed to be 450 answers.",
    "Total is believed to be 450 answers.",
    "Unconfirmed: total is 450 answers.",
    "Total is unverified at 450 answers.",
    "Total was 450 answers.",
    "Total used to be 450 answers.",
])
def test_reported_or_past_evidence_does_not_confirm_plain(evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(PLAIN, evidence)


@pytest.mark.parametrize("evidence", [
    "Якобы всего 450 ответов.",
    "Предположительно всего 450 ответов.",
    "По сообщениям, всего 450 ответов.",
    "По слухам, всего 450 ответов.",
    "Говорят, всего 450 ответов.",
    "Всего было 450 ответов.",
])
def test_reported_or_past_evidence_ru_does_not_confirm_plain(evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(PLAIN_RU, evidence)


@pytest.mark.parametrize("text", [
    PLAIN,
    "Total was 450 answers.",
    "Total is reportedly 450 answers.",
    "Всего было 450 ответов.",
])
def test_same_marker_on_both_sides_still_confirms(text):
    status, _, _ = verify_against_evidence(text, text)
    assert status is AnswerStatus.CONFIRMED
