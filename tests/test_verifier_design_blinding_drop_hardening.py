"""Study-design/blinding/analysis/formulation drops must abstain.

Regression (probe 2026-12-17, HOLES=20/28 twice): "works in a
double-blind/open-label/randomized/randomised/crossover/
multicenter trial", "in the intention-to-treat/post-hoc/
interim/prespecified analysis", "the extended-/immediate-
release/biosimilar drug works", "works twice daily / blinded /
unblinded" and RU equivalents all CONFIRMED the widened bare
claim, masked by the surviving "after" direction token.
Placebo-controlled/single-arm/single-center/per-protocol/once
daily/loading dose and invented qualifiers already abstained.
Fixed at the root in core/verifier.py: scope:blinding/
study_design/analysis_population/formulation/regimen poles,
and the existing dir:double plus frequency poles joined the
exact-scope set in _scope. Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The drug works in a double-blind trial after meals.",
     "The drug works after meals."),
    ("The drug works in an open-label trial after meals.",
     "The drug works after meals."),
    ("The drug works in a placebo-controlled trial after meals.",
     "The drug works after meals."),
    ("The drug works in a randomized trial after meals.",
     "The drug works after meals."),
    ("The drug works in a randomised trial after meals.",
     "The drug works after meals."),
    ("The drug works in a single-arm trial after meals.",
     "The drug works after meals."),
    ("The drug works in a crossover trial after meals.",
     "The drug works after meals."),
    ("The drug works in a multicenter trial after meals.",
     "The drug works after meals."),
    ("The drug works in a single-center trial after meals.",
     "The drug works after meals."),
    ("The drug works in the per-protocol analysis after meals.",
     "The drug works after meals."),
    ("The drug works in the intention-to-treat analysis after meals.",
     "The drug works after meals."),
    ("The drug works in a post-hoc analysis after meals.",
     "The drug works after meals."),
    ("The drug works in an interim analysis after meals.",
     "The drug works after meals."),
    ("The drug works in a prespecified analysis after meals.",
     "The drug works after meals."),
    ("The extended-release drug works after meals.",
     "The drug works after meals."),
    ("The immediate-release drug works after meals.",
     "The drug works after meals."),
    ("The biosimilar drug works after meals.",
     "The drug works after meals."),
    ("The drug works once daily after meals.",
     "The drug works after meals."),
    ("The drug works twice daily after meals.",
     "The drug works after meals."),
    ("The drug works daily after meals.",
     "The drug works after meals."),
    ("The drug works weekly after meals.",
     "The drug works after meals."),
    ("The drug works with a loading dose after meals.",
     "The drug works after meals."),
    ("The drug works blinded after meals.",
     "The drug works after meals."),
    ("The drug works unblinded after meals.",
     "The drug works after meals."),
    ("Препарат работает в двойном слепом исследовании после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в открытом исследовании после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в рандомизированном исследовании после еды.",
     "Препарат работает после еды."),
    ("Препарат работает один раз в день после еды.",
     "Препарат работает после еды."),
    # Invented qualifier narrows to a claim the source never made.
    ("The drug works after meals.",
     "The drug works in a double-blind trial after meals."),
    ("The drug works after meals.",
     "The extended-release drug works after meals."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_dropped_design_blinding_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED[:28])
def test_kept_qualifier_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
