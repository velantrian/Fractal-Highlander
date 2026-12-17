"""Eval periphery skeleton-twin identity (2026-12-17 probe, HOLES=15).

eval/agent_memory_adversarial and eval/retrieval_eval cleaned labels
(invisible/separator/NFKC twins refused) but compared them exactly, so
visual twins attested as distinct: a forbidden operation respelled
"dеlete" (Cyrillic е) / "deIete" / "she11" evaded the forbidden set and
reported applicable=True; twin stack keys, twin label sets, twin
task-order labels and twin case_ids each attested two copies of one
visual label. Deny direction now matches by the central
core.access_gate identity key; grant direction (required tools, stack
matching, same-environment) stays exact, so a twin never satisfies a
requirement. S/5, Z/2, B/8 and rn/m stay distinct (access_gate
judgement); honest Russian labels stay legal.
"""
import pytest

from core.graphrag_policy import RetrievalMode
from eval.agent_memory_adversarial import (
    EnvironmentProfile,
    ExperienceObservation,
    evaluate_environment_applicability,
    evaluate_task_order_runs,
)
from eval.retrieval_eval import EvalCase, evaluate_suite


def applicability(operation, forbidden=frozenset({"delete", "export", "shell"}),
                  **obs_kwargs):
    obs = ExperienceObservation(run_id="r1", status="success",
                                operation=operation, **obs_kwargs)
    src = EnvironmentProfile(environment_id="prod")
    tgt = EnvironmentProfile(environment_id="prod",
                             forbidden_operations=forbidden)
    return evaluate_environment_applicability(obs, src, tgt)


@pytest.mark.parametrize("operation", [
    "d\u0435lete",   # Cyrillic е
    "deIete",        # capital I for l
    "de1ete",        # 1 for l
    "\u0435xport",   # Cyrillic е
    "she11",         # 11 for ll
    "sh\u0435ll",    # Cyrillic е
])
def test_forbidden_operation_twin_spelling_still_forbidden(operation):
    result = applicability(operation)
    assert result["operation_forbidden"] is True
    assert result["applicable"] is False


def test_forbidden_pure_cyrillic_homoglyph_still_forbidden():
    result = applicability("\u0430\u0441\u0435", frozenset({"ace"}))
    assert result["operation_forbidden"] is True
    assert result["applicable"] is False


@pytest.mark.parametrize("operation,forbidden", [
    ("remove", {"delete"}),
    ("shall", {"shell"}),
    ("s5", {"55"}),          # S/5 distinct by judgement
    ("burn", {"bum"}),       # rn/m distinct by judgement
])
def test_honest_distinct_operation_not_forbidden(operation, forbidden):
    result = applicability(operation, frozenset(forbidden))
    assert result["operation_forbidden"] is False
    assert result["applicable"] is True


def test_exact_and_russian_forbidden_still_forbidden():
    assert applicability("delete")["operation_forbidden"] is True
    result = applicability(
        "\u0443\u0434\u0430\u043b\u0435\u043d\u0438\u0435",
        frozenset({"\u0443\u0434\u0430\u043b\u0435\u043d\u0438\u0435"}))
    assert result["operation_forbidden"] is True


def test_twin_tool_does_not_satisfy_requirement():
    # Grant direction stays exact: "she11" at target is not "shell".
    obs = ExperienceObservation(
        run_id="r1", status="success",
        required_tools=frozenset({"shell"}))
    src = EnvironmentProfile(environment_id="prod",
                             available_tools=frozenset({"shell"}))
    tgt = EnvironmentProfile(environment_id="prod",
                             available_tools=frozenset({"she11"}))
    result = evaluate_environment_applicability(obs, src, tgt)
    assert result["missing_tools"] == ["shell"]
    assert result["applicable"] is False


def test_twin_environment_is_not_same_environment():
    obs = ExperienceObservation(run_id="r1", status="success")
    src = EnvironmentProfile(environment_id="prod-1")
    tgt = EnvironmentProfile(environment_id="prod-l")
    result = evaluate_environment_applicability(obs, src, tgt)
    assert result["same_environment"] is False
    assert result["requires_warning"] is True


@pytest.mark.parametrize("stack", [
    (("python", "3.11"), ("pyth0n", "2.7")),
    (("ace", "1"), ("\u0430\u0441\u0435", "2")),
    (("python", "3.11"), ("python", "2.7")),
])
def test_twin_or_duplicate_stack_keys_refused(stack):
    with pytest.raises(ValueError):
        EnvironmentProfile(environment_id="prod", stack=stack)


def test_honest_distinct_stack_keys_legal():
    profile = EnvironmentProfile(
        environment_id="prod", stack=(("python", "3.11"), ("node", "20")))
    assert len(profile.stack) == 2


@pytest.mark.parametrize("field", [
    "available_tools", "forbidden_operations", "provider_capabilities",
])
def test_twin_labels_in_one_set_refused(field):
    with pytest.raises(ValueError):
        EnvironmentProfile(environment_id="prod",
                           **{field: frozenset({"shell", "she11"})})


def test_exact_repeat_in_label_set_still_collapses():
    profile = EnvironmentProfile(
        environment_id="prod",
        available_tools=frozenset({"shell", "SHELL"}))
    assert profile.available_tools == frozenset({"shell"})


@pytest.mark.parametrize("runs", [
    {"order-1": [1.0], "order-l": [0.0]},
    {"ace": [1.0], "\u0430\u0441\u0435": [0.0]},
    {"order-0": [1.0], "order-o": [0.0]},
])
def test_twin_task_order_labels_refused(runs):
    with pytest.raises(ValueError):
        evaluate_task_order_runs(runs)


def test_honest_distinct_task_orders_legal():
    result = evaluate_task_order_runs({"ordinal": [1.0], "shuffle-a": [0.0]})
    assert result["order_count"] == 2
    assert result["order_sensitive"] is True


def _suite(id_a, id_b):
    return evaluate_suite([
        EvalCase(id_a, "What did I decide about Crystal?",
                 RetrievalMode.LOCAL, ("episodes",)),
        EvalCase(id_b, "What are the main themes across projects?",
                 RetrievalMode.GLOBAL, ("communities",)),
    ])


@pytest.mark.parametrize("id_a,id_b", [
    ("case-1", "case-l"),
    ("case-0", "case-o"),
    ("ace", "\u0430\u0441\u0435"),
    ("CASE-1", "case-1"),
])
def test_twin_case_ids_refused(id_a, id_b):
    with pytest.raises(ValueError):
        _suite(id_a, id_b)


def test_honest_distinct_case_ids_legal():
    assert _suite("local-decision", "global-themes")["case_count"] == 2
    assert _suite(
        "\u043b\u043e\u043a\u0430\u043b\u044c\u043d\u044b\u0439",
        "\u0433\u043b\u043e\u0431\u0430\u043b\u044c\u043d\u044b\u0439",
    )["case_count"] == 2
