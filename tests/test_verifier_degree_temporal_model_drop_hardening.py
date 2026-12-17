"""Degree/temporal/model/attribution qualifiers must not drop
(2026-12-17).

"improved slightly/significantly/initially/temporarily after
treatment", "in mice / in vitro, recovered after treatment" and
"arguably improves after treatment" confirmed the widened bare
claim (probe 8/14): the words had no critical pole (temporarily
had dir:temporary, but the direction vanish check was masked by
the surviving "after"). They are scope:* poles now and must match
exactly; inventing one abstains too.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("Recovery improved slightly after treatment.",
     "Recovery improved after treatment."),
    ("Recovery improved significantly after treatment.",
     "Recovery improved after treatment."),
    ("Recovery initially improved after treatment.",
     "Recovery improved after treatment."),
    ("Recovery temporarily improved after treatment.",
     "Recovery improved after treatment."),
    ("In mice, recovery improved after treatment.",
     "Recovery improved after treatment."),
    ("In vitro, cells recovered after treatment.",
     "Cells recovered after treatment."),
    ("Выздоровление временно улучшилось после лечения.",
     "Выздоровление улучшилось после лечения."),
    ("Выздоровление значительно улучшилось после лечения.",
     "Выздоровление улучшилось после лечения."),
    ("Recovery arguably improves after treatment.",
     "Recovery improves after treatment."),
    ("Recovery allegedly improves after treatment.",
     "Recovery improves after treatment."),
    # Invented qualifier narrows to a claim the source never made.
    ("Recovery improved after treatment.",
     "Recovery improved slightly after treatment."),
    ("Recovery improved after treatment.",
     "In mice, recovery improved after treatment."),
]

KEPT = [
    ("Recovery improved slightly after treatment.",
     "Recovery improved slightly after treatment."),
    ("In mice, recovery improved after treatment.",
     "In mice, recovery improved after treatment."),
    ("Recovery temporarily improved after treatment.",
     "Recovery temporarily improved after treatment."),
    ("Recovery improved after treatment.",
     "Recovery improved after treatment."),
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
