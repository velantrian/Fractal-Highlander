"""Restrictor/hedge qualifier drops must abstain, not confirm.

Regression (probe 2026-12-17, HOLES=16/30): "partially/fully
recovered", "presumably real", "in theory/principle, on paper",
"generally/typically/normally/occasionally works", "works in
part / once" and "transient benefit" all CONFIRMED the widened
bare claim, masked by the surviving "after" direction token.
only/только, at least and may/might/probably already abstained.
Fixed at the root in core/verifier.py: scope:partial /
complete_degree / theoretical / habitual / once / transient
poles, presumably joined scope:attribution, and the existing
dir:theory pole joined the exact-scope set.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("Patients partially recovered after treatment.",
     "Patients recovered after treatment."),
    ("Пациенты частично восстановились после лечения.",
     "Пациенты восстановились после лечения."),
    ("Patients fully recovered after treatment.",
     "Patients recovered after treatment."),
    ("The effect is presumably real after treatment.",
     "The effect is real after treatment."),
    ("In theory the drug works after meals.",
     "The drug works after meals."),
    ("In principle the drug works after meals.",
     "The drug works after meals."),
    ("On paper the drug works after meals.",
     "The drug works after meals."),
    ("Теоретически препарат работает после еды.",
     "Препарат работает после еды."),
    ("The drug generally works after meals.",
     "The drug works after meals."),
    ("The drug typically works after meals.",
     "The drug works after meals."),
    ("The drug normally works after meals.",
     "The drug works after meals."),
    ("Patients occasionally improved after treatment.",
     "Patients improved after treatment."),
    ("The drug works in part after meals.",
     "The drug works after meals."),
    ("The drug works once after meals.",
     "The drug works after meals."),
    ("The benefit was transient after treatment.",
     "The benefit was after treatment."),
    ("Эффект был временным после лечения.",
     "Эффект был после лечения."),
    # Already held before the fix; pinned so they stay held.
    ("The drug works only in adults after meals.",
     "The drug works in adults after meals."),
    ("Препарат работает только у взрослых после еды.",
     "Препарат работает у взрослых после еды."),
    ("The drug may work after meals.",
     "The drug works after meals."),
    ("The drug probably works after meals.",
     "The drug works after meals."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_dropped_restrictor_hedge_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_kept_restrictor_hedge_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
