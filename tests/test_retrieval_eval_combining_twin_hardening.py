"""Combining-mark twins must not inflate retrieval-eval evidence.

Probed 2026-12-16 ~02:34 CET: the same measurement re-spelled with a
combining acute (Mn, U+0301) or an enclosing circle (Me, U+20DD) routed
identically yet evaded duplicate-measurement detection, because the suite
signature fingerprinted the raw query and fingerprint() keeps Mn/Me.
One measurement counted as two cases (accuracy evidence doubled).
"""
import pytest

from core.graphrag_policy import RetrievalMode
from eval.retrieval_eval import EvalCase, evaluate_suite

DRIFT = RetrievalMode.DRIFT
BASE = "Why are Crystal and Titan connected?"


def _case(case_id, query):
    return EvalCase(case_id, query, DRIFT, ("episodes", "entities"))


@pytest.mark.parametrize(
    "twin",
    [
        "Why are Crystal and Titan connected\u0301?",  # Mn suffix
        "Why are Crystal and Titan connected\u20dd?",  # Me suffix
        "Wh\u0301y are Crystal and Titan connected?",  # Mn split
        "Wh\u20ddy are Crystal and Titan connected?",  # Me split
        "Why\u0301 are\u20dd Crystal and Titan connected?",
        "Почему эти решения связаны\u0301?",
    ],
)
def test_combining_twin_is_duplicate_measurement(twin):
    base = BASE if twin.startswith("Why") or twin.startswith("Wh") else "Почему эти решения связаны?"
    with pytest.raises(ValueError, match="duplicate case measurement"):
        evaluate_suite([_case("a", base), _case("b", twin)])


def test_genuinely_different_queries_still_distinct():
    suite = evaluate_suite(
        [_case("a", BASE), _case("b", "Why are Crystal and Titan separated?")]
    )
    assert suite["case_count"] == 2


def test_combining_marks_stay_legal_in_a_single_query():
    # Prose is not identity: a lone case may carry diacritics; only the
    # duplicate signature folds them. The stored query stays verbatim.
    case = _case("a", "का निर्णय क्यों जुड़ा है?")
    assert case.query == "का निर्णय क्यों जुड़ा है?"
    assert evaluate_suite([case])["case_count"] == 1
