"""Combination/severity/baseline/design/duration/sex qualifiers
must not drop (2026-12-17).

"works in combination with aspirin", "works in women", "in severe
cases", "works short-term", "improved versus placebo", "in an
observational/subgroup analysis" confirmed the widened bare claim
whenever another direction token ("after") survived (probe 10/20).
Causal (associated->causes) and significance drops already abstained
and are pinned here as held. scope:* poles + dir:women/men/female/
male must match exactly; inventing a qualifier abstains too.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("The drug works in combination with aspirin after meals.",
     "The drug works after meals."),
    ("The drug works in women after meals.",
     "The drug works after meals."),
    ("The drug works in men after meals.",
     "The drug works after meals."),
    ("The drug works in severe cases after meals.",
     "The drug works after meals."),
    ("The drug works short-term after meals.",
     "The drug works after meals."),
    ("The drug works long-term after meals.",
     "The drug works after meals."),
    ("Patients improved versus placebo after treatment.",
     "Patients improved after treatment."),
    ("In an observational study patients improved after treatment.",
     "Patients improved after treatment."),
    ("In a subgroup analysis patients improved after treatment.",
     "Patients improved after treatment."),
    ("Препарат работает у женщин после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у мужчин после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в тяжёлых случаях после еды.",
     "Препарат работает после еды."),
    ("Пациенты улучшились по сравнению с плацебо после лечения.",
     "Пациенты улучшились после лечения."),
    # Invented qualifier narrows to a claim the source never made.
    ("The drug works after meals.",
     "The drug works in women after meals."),
    ("Patients improved after treatment.",
     "Patients improved versus placebo after treatment."),
]

HELD = [
    ("Smoking is associated with lung cancer after years of exposure.",
     "Smoking causes lung cancer after years of exposure."),
    ("The difference was not statistically significant after treatment.",
     "There was no difference after treatment."),
    ("Курение связано с раком лёгких после многих лет.",
     "Курение вызывает рак лёгких после многих лет."),
]


@pytest.mark.parametrize("source,answer", WIDENED + HELD)
def test_widened_claim_abstains(source, answer):
    result = verdict(source, answer)
    assert result.status == "UNKNOWN", (source, answer, result)


@pytest.mark.parametrize("source", [s for s, _ in WIDENED[:5]])
def test_kept_qualifier_still_confirms(source):
    assert verdict(source, source).status == "CONFIRMED"
