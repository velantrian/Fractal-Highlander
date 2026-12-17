"""Endpoint/supervision/subgroup qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=24/26): "improved the
surrogate/secondary/primary endpoint", "improved the biomarker",
"self-/patient-reported pain", "clinically meaningful relief",
"works under supervision / unsupervised / with good adherence /
in infants/newborns/toddlers/boys/girls/volunteers" and RU
equivalents all CONFIRMED the widened bare claim, masked by the
surviving "after" direction token. Invented qualifiers already
abstained. Fixed at the root in core/verifier.py:
scope:endpoint/self_reported/supervision/population poles, and
the existing dir:boys/girls/primary/secondary poles joined the
exact-scope set in _scope. Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The drug improved the surrogate endpoint after meals.",
     "The drug improved the endpoint after meals."),
    ("The drug improved the secondary endpoint after meals.",
     "The drug improved the endpoint after meals."),
    ("The drug improved the primary endpoint after meals.",
     "The drug improved the endpoint after meals."),
    ("The drug improved the biomarker after meals.",
     "The drug improved after meals."),
    ("The drug improved self-reported pain after meals.",
     "The drug improved pain after meals."),
    ("The drug improved patient-reported pain after meals.",
     "The drug improved pain after meals."),
    ("The drug gave clinically meaningful relief after meals.",
     "The drug gave relief after meals."),
    ("The drug works under supervision after meals.",
     "The drug works after meals."),
    ("The drug works unsupervised after meals.",
     "The drug works after meals."),
    ("The drug works with good adherence after meals.",
     "The drug works after meals."),
    ("The drug works in infants after meals.",
     "The drug works after meals."),
    ("The drug works in newborns after meals.",
     "The drug works after meals."),
    ("The drug works in toddlers after meals.",
     "The drug works after meals."),
    ("The drug works in boys after meals.",
     "The drug works after meals."),
    ("The drug works in girls after meals.",
     "The drug works after meals."),
    ("The drug works in volunteers after meals.",
     "The drug works after meals."),
    ("The drug works in healthy volunteers after meals.",
     "The drug works after meals."),
    ("Препарат улучшил суррогатную конечную точку после еды.",
     "Препарат улучшил конечную точку после еды."),
    ("Препарат улучшил вторичную конечную точку после еды.",
     "Препарат улучшил конечную точку после еды."),
    ("Препарат работает под наблюдением после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у младенцев после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у новорождённых после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у добровольцев после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у мальчиков после еды.",
     "Препарат работает после еды."),
    # Invented qualifier narrows to a claim the source never made.
    ("The drug works after meals.",
     "The drug works in infants after meals."),
    ("The drug works after meals.",
     "The drug works under supervision after meals."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_dropped_endpoint_supervision_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED[:20])
def test_kept_qualifier_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
