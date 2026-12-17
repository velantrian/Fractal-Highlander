"""Likelihood/degree and numeric-approx qualifiers must not drop
(2026-12-17).

"likely improves after treatment" and "barely works after restart"
confirmed the widened certainty claim: dir:likely/dir:barely poles
existed, but the direction vanish check only fired when every pole
vanished, so the surviving "after" masked the drop. "Up to 5",
"about 5", "around 5", "roughly 5" and «около 5» had no comparator
at all and confirmed the exact "5". Probability/degree poles now
match exactly in the scope set; about/around/roughly/около/up to
are comparators only when anchored to a following digit, so prose
uses ("about recovery", "up to you") stay legal.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("The drug likely improves recovery after treatment.",
     "The drug improves recovery after treatment."),
    ("The drug is unlikely to improve recovery after treatment.",
     "The drug improves recovery after treatment."),
    ("The cache barely works after restart.",
     "The cache works after restart."),
    ("The cache hardly works after restart.",
     "The cache works after restart."),
    ("Up to 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("About 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("Around 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("Roughly 5 patients improved after treatment.",
     "5 patients improved after treatment."),
    ("Около 5 пациентов выздоровели после лечения.",
     "5 пациентов выздоровели после лечения."),
    # Invented qualifier narrows to a claim the source never made.
    ("Patients improved after treatment.",
     "About 5 patients improved after treatment."),
    ("The drug improves recovery after treatment.",
     "The drug likely improves recovery after treatment."),
]

KEPT = [
    ("The drug likely improves recovery after treatment.",
     "The drug likely improves recovery after treatment."),
    ("Up to 5 patients improved after treatment.",
     "Up to 5 patients improved after treatment."),
    ("About 5 patients improved after treatment.",
     "About 5 patients improved after treatment."),
    ("Patients improved after treatment.",
     "Patients improved after treatment."),
    # Prose about/up to without a digit is not a numeric bound.
    ("The report is about recovery after treatment.",
     "The report is about recovery after treatment."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_qualifier_drop_abstains(source, answer):
    res = verdict(source, answer)
    assert res.status == "UNKNOWN"
    assert res.verified_source_ids == ()


@pytest.mark.parametrize("source,answer", KEPT)
def test_kept_qualifier_confirms(source, answer):
    res = verdict(source, answer)
    assert res.status == "CONFIRMED"
