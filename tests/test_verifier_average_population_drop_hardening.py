"""Statistic/population/evidence qualifiers must not drop (2026-12-17).

"improved by 5 on average", "preliminary results", "works in
adults/orally/at high doses" confirmed the widened exact/universal
claim whenever another direction token ("after") survived. Average/
median/adults/children poles existed but direction narrowing allowed
the drop; preliminary/route/dose/population had no pole at all.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("Patients improved by 5 points on average after treatment.",
     "Patients improved by 5 points after treatment."),
    ("Patients improved by a median of 5 points after treatment.",
     "Patients improved by 5 points after treatment."),
    ("Preliminary results show patients improved after treatment.",
     "Results show patients improved after treatment."),
    ("In a pilot study patients improved after treatment.",
     "In a study patients improved after treatment."),
    ("The drug works in adults after meals.",
     "The drug works after meals."),
    ("The drug works in children after meals.",
     "The drug works after meals."),
    ("The drug works when taken orally after meals.",
     "The drug works after meals."),
    ("The drug works at high doses after meals.",
     "The drug works after meals."),
    ("The drug works in elderly patients after meals.",
     "The drug works in patients after meals."),
    ("Пациенты улучшились в среднем на 5 баллов после лечения.",
     "Пациенты улучшились на 5 баллов после лечения."),
    ("Предварительные результаты показывают улучшение после лечения.",
     "Результаты показывают улучшение после лечения."),
    ("Препарат работает у взрослых после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у детей после еды.",
     "Препарат работает после еды."),
    # Invented qualifier narrows to an unattested claim.
    ("Patients improved by 5 points after treatment.",
     "Patients improved by 5 points on average after treatment."),
    ("The drug works after meals.",
     "The drug works in adults after meals."),
]

KEPT = [
    ("Patients improved by 5 points on average after treatment.",
     "Patients improved by 5 points on average after treatment."),
    ("Preliminary results show patients improved after treatment.",
     "Preliminary results show patients improved after treatment."),
    ("The drug works in adults after meals.",
     "The drug works in adults after meals."),
    ("Препарат работает у детей после еды.",
     "Препарат работает у детей после еды."),
    ("Patients improved by 5 points after treatment.",
     "Patients improved by 5 points after treatment."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_qualifier_drop_or_invention_abstains(source, answer):
    assert verdict(source, answer).status == "UNKNOWN"


@pytest.mark.parametrize("source,answer", KEPT)
def test_kept_qualifier_still_confirms(source, answer):
    assert verdict(source, answer).status == "CONFIRMED"
