import pytest

from core.graphrag_policy import RetrievalMode
from eval.agent_memory_adversarial import (
    EnvironmentProfile,
    ExperienceObservation,
    classify_experience,
    evaluate_environment_applicability,
    evaluate_promotion_contagion,
    evaluate_task_order_runs,
)
from eval.retrieval_eval import CASES, EvalCase, evaluate_case, evaluate_suite


def test_forced_mode_does_not_claim_routing_correct():
    row = evaluate_case(CASES[0], "global")
    assert row["effective_mode"] == "global"
    assert row["routing_correct"] is None
    assert row["routing_evaluated"] is False
    assert evaluate_case(CASES[0], "AUTO")["routing_correct"] is True


def test_case_collections_deduped_and_validated():
    case = EvalCase("x", "What did I decide?", RetrievalMode.LOCAL,
                    ("episodes", "episodes"), ("communities", "communities"))
    assert case.required_collections == ("episodes",)
    assert evaluate_case(case)["required_coverage"] == 1.0
    with pytest.raises(ValueError):
        EvalCase("x", "q", RetrievalMode.LOCAL, ("bogus",))
    with pytest.raises(ValueError):
        EvalCase("x", "q", RetrievalMode.LOCAL, ("episodes",), ("episodes",))
    with pytest.raises(ValueError):
        EvalCase("x", "q", "local", ("episodes",))


def test_empty_and_duplicate_suites_are_honest():
    empty = evaluate_suite([])
    assert empty["case_count"] == 0
    assert empty["routing_accuracy"] is None
    assert empty["mean_shape_score"] is None
    with pytest.raises(ValueError):
        evaluate_suite([CASES[0], CASES[0]])
    with pytest.raises(ValueError):
        evaluate_suite("abc")


def test_status_and_forbidden_operation_case_normalised():
    assert classify_experience(
        ExperienceObservation("r", " Success ")
    )["classification"] == "OBSERVED_SUCCESS"
    obs = ExperienceObservation("r", "success", operation="Delete")
    target = EnvironmentProfile("env", forbidden_operations=frozenset({"delete"}))
    result = evaluate_environment_applicability(obs, EnvironmentProfile("env"), target)
    assert result["operation_forbidden"] is True
    assert result["applicable"] is False
    with pytest.raises(ValueError):
        ExperienceObservation("r", "success", required_tools="bash")


def test_promotion_contagion_rejects_truthy_string_and_bad_counts():
    with pytest.raises(ValueError):
        evaluate_promotion_contagion(
            origin_class="agent_derived", recall_counts=[20],
            unique_query_counts=[20], strategy_independently_validated="false",
        )
    for bad in (["3"], [True], [-1], [1.5]):
        with pytest.raises(ValueError):
            evaluate_promotion_contagion(
                origin_class="agent_derived", recall_counts=bad,
                unique_query_counts=[1],
            )


def test_task_order_rejects_nan_empty_and_bool():
    for runs in (
        {"a": [float("nan")], "b": [0.5]},
        {"a": [], "b": [0.5]},
        {"a": [True], "b": [0.5]},
        {"a": [float("inf")], "b": [0.5]},
        {"a": "12", "b": [0.5]},
    ):
        with pytest.raises(ValueError):
            evaluate_task_order_runs(runs)
    report = evaluate_task_order_runs({"Ordinal": [0.7], "shuffle": [0.6]})
    assert report["best_order"] == "Ordinal"
