"""Route/population/setting/regimen qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=22/28): "works when inhaled /
on an empty stomach / in adolescents / in renal or hepatic
impairment / in inpatients or outpatients / in chronic or acute
cases / as adjunctive therapy or monotherapy / preventively /
symptomatic relief / as first-line therapy / in hospital or at
home / in diabetic patients or smokers / nocturnal symptoms" all
CONFIRMED the widened bare claim, masked by the surviving "after"
direction token. fasting/натощак, low/high-dose, tablet and
breastfeeding already abstained and are pinned here as held.
Fixed at the root in core/verifier.py: scope:route/fasting/
population/setting/course/regimen/nocturnal poles, and the
existing dir:acute pole joined the exact-scope set. Inventing a
qualifier abstains too; exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The drug works when inhaled after meals.",
     "The drug works after meals."),
    ("The drug works on an empty stomach after waking.",
     "The drug works after waking."),
    ("The drug works in adolescents after meals.",
     "The drug works after meals."),
    ("The drug works in patients with renal impairment after meals.",
     "The drug works after meals."),
    ("The drug works in patients with hepatic impairment after meals.",
     "The drug works after meals."),
    ("The drug works in inpatients after meals.",
     "The drug works after meals."),
    ("The drug works in outpatients after meals.",
     "The drug works after meals."),
    ("The drug works in chronic cases after meals.",
     "The drug works after meals."),
    ("The drug works in acute cases after meals.",
     "The drug works after meals."),
    ("The drug works as adjunctive therapy after meals.",
     "The drug works after meals."),
    ("The drug works as monotherapy after meals.",
     "The drug works after meals."),
    ("The drug works preventively after exposure.",
     "The drug works after exposure."),
    ("The drug gives symptomatic relief after meals.",
     "The drug gives relief after meals."),
    ("The drug works as first-line therapy after meals.",
     "The drug works after meals."),
    ("The drug works in hospital after meals.",
     "The drug works after meals."),
    ("The drug works at home after meals.",
     "The drug works after meals."),
    ("The drug works in diabetic patients after meals.",
     "The drug works after meals."),
    ("The drug works in smokers after meals.",
     "The drug works after meals."),
    ("The drug reduces nocturnal symptoms after meals.",
     "The drug reduces symptoms after meals."),
    ("Препарат работает при ингаляции после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у подростков после еды.",
     "Препарат работает после еды."),
    ("Препарат работает при хронических случаях после еды.",
     "Препарат работает после еды."),
    ("Препарат работает при острых случаях после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в стационаре после еды.",
     "Препарат работает после еды."),
    # Invented qualifier narrows to a claim the source never made.
    ("The drug works after meals.",
     "The drug works in adolescents after meals."),
    ("The drug works after meals.",
     "The drug works at home after meals."),
]

HELD = [
    ("The drug works while fasting after waking.",
     "The drug works after waking."),
    ("Препарат работает натощак после пробуждения.",
     "Препарат работает после пробуждения."),
    ("Low-dose treatment works after meals.",
     "Treatment works after meals."),
    ("The drug works in breastfeeding women after meals.",
     "The drug works after meals."),
]


@pytest.mark.parametrize("source,answer", WIDENED + HELD)
def test_dropped_route_population_setting_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED[:20])
def test_kept_qualifier_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
