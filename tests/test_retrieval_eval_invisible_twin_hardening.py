"""Invisible/blank twins must not inflate retrieval-eval evidence.

Probed 2026-12-15 ~19:00 CET: case_id "case-1" + U+2800 (braille blank),
private-use, object-replacement or NBSP spellings were accepted as distinct
cases (suite count 2, accuracy 1.0 for one measurement), and an
invisible/combining-only query was attested with a routing verdict.
"""
import pytest

from core.graphrag_policy import RetrievalMode
from eval.retrieval_eval import CASES, EvalCase, evaluate_case, evaluate_suite

GLOBAL = RetrievalMode.GLOBAL


def _case(case_id="c1", query="What themes?"):
    return EvalCase(case_id, query, GLOBAL, ("communities",), ("episodes",))


@pytest.mark.parametrize(
    "case_id",
    [
        "case-1\u2800",  # braille blank
        "case-1\ue000",  # private use
        "case-1\ufffc",  # object replacement
        "case-1\u3164",  # Hangul filler blank
        "case-1\ufe0f",  # variation selector
        "case\u00a01",  # NBSP twin of a space
        "case-1\u0378",  # unassigned (Cn)
        "---",  # punctuation only: no visible base
        "\u0301",  # combining only
    ],
)
def test_invisible_or_baseless_case_id_rejected(case_id):
    with pytest.raises(ValueError):
        _case(case_id=case_id)


@pytest.mark.parametrize(
    "query",
    ["\u2800\ue000", "\u0301", "What themes?\u2800", "What\ue000 themes?"],
)
def test_invisible_or_baseless_query_rejected(query):
    with pytest.raises(ValueError):
        _case(query=query)


def test_nfd_case_id_is_same_case_not_a_twin():
    assert _case(case_id="cafe\u0301-1").case_id == "café-1"
    with pytest.raises(ValueError, match="duplicate case_id"):
        evaluate_suite([_case("café-1"), _case("cafe\u0301-1", "Other themes?")])


def test_nbsp_query_folds_to_plain_space():
    assert _case(query="Какие\u00a0темы?").query == "Какие темы?"


def test_invisible_requested_mode_rejected():
    with pytest.raises(ValueError):
        evaluate_case(_case(), "auto\u2800")


def test_honest_cases_still_evaluate():
    assert _case(case_id="кейс-1", query="Какие темы?").case_id == "кейс-1"
    suite = evaluate_suite(CASES)
    assert suite["case_count"] == 6
    assert suite["routing_accuracy"] == 1.0
