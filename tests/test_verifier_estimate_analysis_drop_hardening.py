"""Estimate/analysis-condition qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=22/24, residual 2/24 after the
first partial fix): "estimated/projected/simulated effect",
"adjusted/unadjusted/crude effect", "improved in responders / per
protocol", "works when fasting", "single/repeated dosing", "under
laboratory conditions / in silico", "anecdotal reports" and
"unpublished data" all CONFIRMED the widened bare claim, masked by
surviving "after". Fixed at the root in core/verifier.py:
scope:estimate/adjusted/analysis_population/fasting/regimen/
laboratory/anecdotal/unpublished poles (EN+RU), and the pre-existing
dir:single / dir:unpublished poles joined the exact-scope set in
_scope (direction narrowing had allowed dropping them).
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The estimated effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("The projected effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("The simulated effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("The adjusted effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("The unadjusted effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("The crude effect appeared after treatment.",
     "The effect appeared after treatment."),
    ("Patients improved after treatment in responders.",
     "Patients improved after treatment."),
    ("Patients improved after treatment per protocol.",
     "Patients improved after treatment."),
    ("The drug works after meals when fasting.",
     "The drug works after meals."),
    ("A single dose works after meals.",
     "A dose works after meals."),
    ("Repeated dosing works after meals.",
     "Dosing works after meals."),
    ("The drug works after meals under laboratory conditions.",
     "The drug works after meals."),
    ("The effect appeared after treatment in silico.",
     "The effect appeared after treatment."),
    ("Anecdotal reports say the drug works after meals.",
     "Reports say the drug works after meals."),
    ("Unpublished data show the drug works after meals.",
     "Data show the drug works after meals."),
    ("Расчётный эффект появился после лечения.",
     "Эффект появился после лечения."),
    ("Оценочный эффект появился после лечения.",
     "Эффект появился после лечения."),
    ("Скорректированный эффект появился после лечения.",
     "Эффект появился после лечения."),
    ("Пациенты улучшились после лечения натощак.",
     "Пациенты улучшились после лечения."),
    ("Однократная доза работает после еды.",
     "Доза работает после еды."),
    ("Эффект появился после лечения в лабораторных условиях.",
     "Эффект появился после лечения."),
    ("Неопубликованные данные показывают эффект после лечения.",
     "Данные показывают эффект после лечения."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_widened_extract_abstains(source, answer):
    assert _status(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_kept_qualifier_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
