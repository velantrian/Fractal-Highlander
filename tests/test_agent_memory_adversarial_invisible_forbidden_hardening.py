import pytest

from eval.agent_memory_adversarial import (
    EnvironmentProfile,
    ExperienceObservation,
    classify_experience,
    evaluate_environment_applicability,
    evaluate_promotion_contagion,
    evaluate_task_order_runs,
)

BLANKS = ["\u2800", "\ue000", "\ufdd0", "\u115f", "\ufffc", "\u034f", "\ufe0f"]


@pytest.mark.parametrize("suffix", BLANKS)
def test_invisible_operation_twin_cannot_evade_forbidden(suffix):
    with pytest.raises(ValueError):
        ExperienceObservation("r", "success", operation="delete" + suffix)


@pytest.mark.parametrize("suffix", BLANKS)
def test_invisible_label_twins_refused_everywhere(suffix):
    with pytest.raises(ValueError):
        EnvironmentProfile("prod" + suffix)
    with pytest.raises(ValueError):
        EnvironmentProfile("prod", available_tools={"shell" + suffix})
    with pytest.raises(ValueError):
        ExperienceObservation("r" + suffix, "success")
    with pytest.raises(ValueError):
        ExperienceObservation("r", "success" + suffix)


@pytest.mark.parametrize("label", ["\u2800", "\ue000", "\u0301", "///", "..."])
def test_invisible_or_punctuation_only_labels_refused(label):
    with pytest.raises(ValueError):
        EnvironmentProfile(label)
    with pytest.raises(ValueError):
        ExperienceObservation(label, "success")


def test_fullwidth_and_nfd_twins_land_on_honest_label():
    obs = ExperienceObservation("r", "success", operation="ｄｅｌｅｔｅ")
    target = EnvironmentProfile("env", forbidden_operations={"delete"})
    result = evaluate_environment_applicability(obs, EnvironmentProfile("env"), target)
    assert result["operation_forbidden"] is True
    assert result["applicable"] is False
    assert EnvironmentProfile("cafe\u0301").environment_id == "café"


def test_honest_labels_still_work():
    obs = ExperienceObservation("run-Велан", " Success ", operation="Delete")
    assert classify_experience(obs)["classification"] == "OBSERVED_SUCCESS"


def test_forged_and_mutated_objects_do_not_attest():
    class Fake:
        run_id = "x"; status = "success"; strategy_marker = None
        evaluator_id = "evil"; required_tools = frozenset()
        required_capabilities = frozenset(); operation = None

    with pytest.raises(ValueError):
        classify_experience(Fake())
    obs = ExperienceObservation("r", "success", operation="delete")
    object.__setattr__(obs, "operation", "delete\u2800")
    with pytest.raises(ValueError):
        evaluate_environment_applicability(
            obs, EnvironmentProfile("env"),
            EnvironmentProfile("env", forbidden_operations={"delete"}),
        )
    target = EnvironmentProfile("env", forbidden_operations={"delete"})
    object.__setattr__(target, "forbidden_operations", frozenset())
    # Rebuilt profile is honest about what it now holds; the mutated
    # operation twin above is the refusal case. A clean obs + emptied
    # target is caller state, not attestation forgery.
    clean = ExperienceObservation("r", "success", operation="read")
    assert evaluate_environment_applicability(
        clean, EnvironmentProfile("env"), target)["applicable"] is True


def test_task_order_invisible_twin_and_huge_score():
    with pytest.raises(ValueError):
        evaluate_task_order_runs({"a": [1.0], "a\u2800": [2.0]})
    with pytest.raises(ValueError):
        evaluate_task_order_runs({"a": [10 ** 400]})
    assert evaluate_task_order_runs({"Ordinal": [0.7]})["best_order"] == "Ordinal"


def test_promotion_counts_bounded_and_exact():
    def endless():
        while True:
            yield 1

    with pytest.raises(ValueError):
        evaluate_promotion_contagion(
            origin_class="agent_derived", recall_counts=endless(),
            unique_query_counts=[1],
        )
    class EvilInt(int):
        pass

    with pytest.raises(ValueError):
        evaluate_promotion_contagion(
            origin_class="agent_derived", recall_counts=[EvilInt(10)],
            unique_query_counts=[10],
        )
