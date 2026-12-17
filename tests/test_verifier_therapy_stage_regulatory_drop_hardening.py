"""Therapy/stage/regulatory/model/reversibility drops must abstain.

Regression (probe 2026-12-17, HOLES=27/69 EN + 18/20 RU):
"works in animals / in cell culture / for compassionate use /
under emergency authorization / in a phase 1 trial / as
adjuvant, neoadjuvant, maintenance, induction or salvage
therapy / in newly diagnosed or fasted patients / in early-
or late-stage, advanced or localized disease / reversibly,
irreversibly, permanently, therapeutically,
sex-specifically, by injection / in mild cases" and RU
equivalents all CONFIRMED the widened bare claim, masked by
the surviving "after" direction token. In vitro/vivo,
mice/rats, off-label, first-line, metastatic, severe/
moderate and RU лёгких/натощак already abstained. Fixed at
the root in core/verifier.py: scope:model/regulatory/
study_design/regimen/population/fasting/route/stage/
reversibility poles, dir:animal/dir:permanent joined the
exact-scope set in _scope, and scope:severity for "mild" is
re-asserted after the taste:mild row that overrode it.
Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The drug works in animals after meals.",
     "The drug works after meals."),
    ("The drug works in cell culture after meals.",
     "The drug works after meals."),
    ("The drug works for compassionate use after meals.",
     "The drug works after meals."),
    ("The drug works under emergency authorization after meals.",
     "The drug works after meals."),
    ("The drug works in a phase 1 trial after meals.",
     "The drug works after meals."),
    ("The drug works in a phase 2 trial after meals.",
     "The drug works after meals."),
    ("The drug works as adjuvant therapy after meals.",
     "The drug works after meals."),
    ("The drug works as neoadjuvant therapy after meals.",
     "The drug works after meals."),
    ("The drug works as maintenance therapy after meals.",
     "The drug works after meals."),
    ("The drug works as induction therapy after meals.",
     "The drug works after meals."),
    ("The drug works as salvage therapy after meals.",
     "The drug works after meals."),
    ("The drug works in newly diagnosed patients after meals.",
     "The drug works after meals."),
    ("The drug works in fasted patients after meals.",
     "The drug works after meals."),
    ("The drug works in early-stage disease after meals.",
     "The drug works after meals."),
    ("The drug works in late-stage disease after meals.",
     "The drug works after meals."),
    ("The drug works in advanced disease after meals.",
     "The drug works after meals."),
    ("The drug works in localized disease after meals.",
     "The drug works after meals."),
    ("The drug works reversibly after meals.",
     "The drug works after meals."),
    ("The drug works irreversibly after meals.",
     "The drug works after meals."),
    ("The drug works permanently after meals.",
     "The drug works after meals."),
    ("The drug works therapeutically after meals.",
     "The drug works after meals."),
    ("The drug works sex-specifically after meals.",
     "The drug works after meals."),
    ("The drug works by injection after meals.",
     "The drug works after meals."),
    ("The drug works in mild cases after meals.",
     "The drug works after meals."),
    ("Препарат работает на животных после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в культуре клеток после еды.",
     "Препарат работает после еды."),
    ("Препарат работает из сострадания после еды.",
     "Препарат работает после еды."),
    ("Препарат работает по экстренному разрешению после еды.",
     "Препарат работает после еды."),
    ("Препарат работает в исследовании фазы 1 после еды.",
     "Препарат работает после еды."),
    ("Препарат работает как адъювантная терапия после еды.",
     "Препарат работает после еды."),
    ("Препарат работает как поддерживающая терапия после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у впервые диагностированных пациентов "
     "после еды.",
     "Препарат работает после еды."),
    ("Препарат работает на ранней стадии после еды.",
     "Препарат работает после еды."),
    ("Препарат работает при распространённом заболевании после еды.",
     "Препарат работает после еды."),
    ("Препарат работает обратимо после еды.",
     "Препарат работает после еды."),
    ("Препарат работает постоянно после еды.",
     "Препарат работает после еды."),
    # Invented qualifier narrows to a claim the source never made.
    ("The drug works after meals.",
     "The drug works as adjuvant therapy after meals."),
    ("The drug works after meals.",
     "The drug works in animals after meals."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_dropped_therapy_stage_regulatory_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED[:36])
def test_kept_qualifier_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
