"""Wanted-claim prefilter speed hardening (2026-12-17).

Evidence occurrences were built for every token of every sentence,
then all but the claimed numeric tokens were discarded.  On a
500-fact evidence line with one claim, tokenising sentences that
could not state the claim was about half the verify cost
(20.8 -> 10.6 ms median).  The substring prefilter can only
over-include: a token equal to a claim appears verbatim in its
sentence, and ``1842`` inside ``11842`` falls through to the full
path and still abstains.
"""

import time

import pytest

from core import answer_verifier
from core.answer_verifier import verify_against_evidence

_BIG_EVIDENCE = " ".join(
    f"Entity{i} was founded in {1800 + i} in City{i}."
    for i in range(500))


def test_claim_found_in_big_evidence():
    status, _snippets, _ = verify_against_evidence(
        "Entity42 was founded in 1842 in City42.", _BIG_EVIDENCE)
    assert status is not None


def test_wrong_year_in_big_evidence_still_abstains():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Entity42 was founded in 9999 in City42.", _BIG_EVIDENCE)


def test_substring_inside_larger_token_does_not_confirm():
    # "1842" is a substring of the evidence sentence, so the
    # prefilter lets it through; the token check must still refuse.
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Код 1842 подтверждён.", "Код 11842 подтверждён.")


def test_range_member_does_not_confirm():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "12 единиц.", "Диапазон 10-12 единиц задан.")


def test_negated_evidence_does_not_confirm_plain_claim():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "450 ответов.", "Не 450, а 260 ответов.")


def test_question_evidence_does_not_confirm():
    with pytest.raises(ValueError):
        verify_against_evidence(
            "450 ответов.", "Вопрос: 450 ответов?")


def test_sentences_without_claim_are_not_tokenised(monkeypatch):
    calls = []
    real_tokenize = answer_verifier._tokenize

    def counting(text):
        calls.append(text)
        return real_tokenize(text)

    monkeypatch.setattr(answer_verifier, "_tokenize", counting)
    verify_against_evidence(
        "Entity42 was founded in 1842 in City42.", _BIG_EVIDENCE)
    # Answer sentence + its clause + the one evidence sentence that
    # can state the claim (sentence + clause); never ~500 sentences.
    assert len(calls) <= 8


def test_big_evidence_verify_within_budget():
    verify_against_evidence(
        "Entity42 was founded in 1842 in City42.", _BIG_EVIDENCE)
    start = time.perf_counter()
    for _ in range(20):
        verify_against_evidence(
            "Entity42 was founded in 1842 in City42.", _BIG_EVIDENCE)
    elapsed = time.perf_counter() - start
    # ~10 ms per call after the prefilter; generous ceiling so a
    # loaded shared box does not flake, still catches losing it.
    assert elapsed < 1.0
