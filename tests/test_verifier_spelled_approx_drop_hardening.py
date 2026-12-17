"""Spelled-out approximations must not drop (2026-12-17).

Digit-anchored "about 5" / «около 5» were closed earlier, but
"about five patients" / «около пяти пациентов» still confirmed the
exact widened claim. The comparator anchor now accepts EN/RU number
words; prose uses ("about recovery") stay legal.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("About five patients improved after treatment.",
     "Five patients improved after treatment."),
    ("Up to five patients improved after treatment.",
     "Five patients improved after treatment."),
    ("Around twenty patients improved after treatment.",
     "Twenty patients improved after treatment."),
    ("Roughly ten patients improved after treatment.",
     "Ten patients improved after treatment."),
    ("About a dozen patients improved after treatment.",
     "A dozen patients improved after treatment."),
    ("About a hundred patients improved after treatment.",
     "A hundred patients improved after treatment."),
    ("Около пяти пациентов улучшились после лечения.",
     "Пяти пациентов улучшились после лечения."),
    ("Около десяти пациентов улучшились после лечения.",
     "Десяти пациентов улучшились после лечения."),
    ("Около тысячи пациентов улучшились после лечения.",
     "Тысячи пациентов улучшились после лечения."),
]

KEPT = [
    ("About five patients improved after treatment.",
     "About five patients improved after treatment."),
    ("Около пяти пациентов улучшились после лечения.",
     "Около пяти пациентов улучшились после лечения."),
    ("The report is about recovery after treatment.",
     "Recovery after treatment."),
    ("Five patients improved after treatment.",
     "Five patients improved after treatment."),
    ("About 5 patients improved after treatment.",
     "About 5 patients improved after treatment."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_spelled_approx_drop_abstains(source, answer):
    assert verdict(source, answer).status == "UNKNOWN"


@pytest.mark.parametrize("source,answer", KEPT)
def test_kept_or_prose_still_confirms(source, answer):
    assert verdict(source, answer).status == "CONFIRMED"
