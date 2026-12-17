"""Prospective/analysis-population/disease-state drops must abstain.

Regression (probe 2026-12-17, HOLES=16/22): "works in a
prospective cohort / in the sensitivity analysis / in
completers / in the as-treated population / in refractory or
treatment-naive patients / after washout / in the run-in
period / on the composite endpoint / radiographically /
histologically / in metastatic disease / in relapsed
patients" and RU «у рефрактерных пациентов», «по суррогатной
конечной точке», «у пациентов с метастазами» all CONFIRMED
the widened bare claim, masked by the surviving "after"
direction token. Retrospective/biomarker-positive/surrogate
EN/patient-reported/maximum tolerated already abstained.
Fixed at the root in core/verifier.py: scope:study_design/
analysis_population/population/regimen/endpoint poles, and
the existing dir:composite pole joined the exact-scope set
in _scope. Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ("The drug works in a prospective cohort after meals.",
     "The drug works after meals."),
    ("The drug works in the sensitivity analysis after meals.",
     "The drug works after meals."),
    ("The drug works in completers after meals.",
     "The drug works after meals."),
    ("The drug works in the as-treated population after meals.",
     "The drug works after meals."),
    ("The drug works in refractory patients after meals.",
     "The drug works after meals."),
    ("The drug works in treatment-naive patients after meals.",
     "The drug works after meals."),
    ("The drug works after washout after meals.",
     "The drug works after meals."),
    ("The drug works in the run-in period after meals.",
     "The drug works after meals."),
    ("The drug works on the composite endpoint after meals.",
     "The drug works after meals."),
    ("The drug works radiographically after meals.",
     "The drug works after meals."),
    ("The drug works histologically after meals.",
     "The drug works after meals."),
    ("The drug works in metastatic disease after meals.",
     "The drug works after meals."),
    ("The drug works in relapsed patients after meals.",
     "The drug works after meals."),
    ("Препарат работает у рефрактерных пациентов после еды.",
     "Препарат работает после еды."),
    ("Препарат работает по суррогатной конечной точке после еды.",
     "Препарат работает после еды."),
    ("Препарат работает у пациентов с метастазами после еды.",
     "Препарат работает после еды."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_dropped_prospective_population_abstains(source, answer):
    assert _status(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_kept_prospective_population_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
