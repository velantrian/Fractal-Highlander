"""Retrieval-eval evidence must not be forgeable by subclass hooks.

Probed 2026-12-15: a str subclass forced mode "global" reported itself as
"auto" with routing_correct=True; a lying collection label cleaned itself
into another collection; an EvalCase subclass skipping __post_init__ (or a
frozen case mutated via object.__setattr__) reported coverage 1.0 for an
empty required set; the same measurement under fresh ids inflated accuracy.
"""
import pytest

from core.graphrag_policy import RetrievalMode
from eval.retrieval_eval import EvalCase, evaluate_case, evaluate_suite

LOCAL = RetrievalMode.LOCAL


class _EvilMode(str):
    def strip(self, *args):
        return self

    def casefold(self):
        return "auto"


class _EvilLabel(str):
    def strip(self, *args):
        return "episodes"

    def casefold(self):
        return "episodes"


def _case(case_id="c1", query="When was it merged?", required=("episodes",), forbidden=()):
    return EvalCase(case_id, query, LOCAL, required, forbidden)


def test_forced_mode_subclass_cannot_claim_auto_routing():
    row = evaluate_case(_case(), _EvilMode("global"))
    assert row["requested_mode"] == "global"
    assert row["routing_correct"] is None
    assert row["routing_evaluated"] is False


def test_collection_label_subclass_cannot_swap_collection():
    case = _case(required=(_EvilLabel("communities"),))
    assert case.required_collections == ("communities",)


def test_case_id_subclass_uses_real_characters():
    with pytest.raises(ValueError):
        _case(case_id=_EvilLabel("x" * 5000))
    # A benign subclass with honest content still works, as a plain str.
    case = _case(case_id=_EvilLabel("real-id"))
    assert case.case_id == "real-id"
    assert type(case.case_id) is str


def test_skipped_post_init_and_frozen_mutation_are_revalidated():
    class RawCase(EvalCase):
        def __post_init__(self):
            pass

    with pytest.raises(ValueError):
        evaluate_case(RawCase("raw", "When?", LOCAL, (), ()))
    with pytest.raises(ValueError):
        evaluate_case(RawCase("raw", "When?", LOCAL, ("secrets",), ()))
    case = _case()
    object.__setattr__(case, "required_collections", ())
    with pytest.raises(ValueError):
        evaluate_case(case)


def test_query_control_and_line_separators_rejected_tab_allowed():
    for query in ("line1\nFAKE routing_correct=true", "q\u0085next", "q\u2028sep", "q\u2029sep"):
        with pytest.raises(ValueError):
            _case(query=query)
    assert _case(query="when\twas it merged?").query.startswith("when\t")


def test_lookalike_and_case_variant_ids_rejected():
    with pytest.raises(ValueError):
        _case(case_id="c\u0430se-1")  # Cyrillic а renders as Latin a
    with pytest.raises(ValueError):
        evaluate_suite([_case("case-1"), _case("CASE-1", query="What themes across corpus?")])


def test_same_measurement_under_fresh_ids_is_not_more_evidence():
    with pytest.raises(ValueError):
        evaluate_suite([_case("a"), _case("b")])
    with pytest.raises(ValueError):
        evaluate_suite([_case("a"), _case("b", query="  WHEN   was it merged? ")])
    # Same query measuring a different shape is a distinct measurement.
    report = evaluate_suite([
        _case("a"),
        _case("b", required=("episodes", "entities")),
    ])
    assert report["case_count"] == 2


def test_suite_rejects_non_cases_and_failing_iterable_cleanly():
    with pytest.raises(ValueError):
        evaluate_suite([_case(), "not-a-case"])

    def broken():
        yield _case()
        raise RuntimeError("boom postgresql://secret-host/db")

    with pytest.raises(ValueError) as excinfo:
        evaluate_suite(broken())
    assert "secret-host" not in str(excinfo.value)


def test_honest_suite_still_measures():
    report = evaluate_suite()
    assert report["routing_accuracy"] == 1.0
    assert report["mean_shape_score"] == 1.0
    assert report["claims"]["measures_truth"] is False
