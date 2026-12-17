"""Planned-impossible budget + single-char ideograph token (2026-12-16).

Red probe: budget 1..5 for id "e1" attested planned while apply()
could only omit everything ("[e1] x" is 6 chars); a lone 猫/犬/あ/한
keyword planned unknown over an index literally keyed by that word.
"""
import pytest

from core.observer import (
    EssenceState, IndexEntry, ObserverPlan, ObserverPlanner)


def _state(label="memory place", keywords=("memory",), entry_id="e1"):
    return EssenceState(
        owner="velan", scope="test", gist="memory graph",
        goal="find memory",
        index=(IndexEntry(entry_id, "memory", label, keywords, "doc1"),))


@pytest.mark.parametrize("budget", [0, 1, 4, 5])
def test_budget_below_smallest_block_is_unknown_not_planned(budget):
    plan = ObserverPlanner().plan("memory?", _state(), budget_chars=budget)
    assert plan.status == "unknown"
    assert plan.selected_ids == ()
    assert plan.excluded_ids == ("e1",)


def test_budget_exactly_smallest_block_plans_and_renders():
    planner = ObserverPlanner()
    plan = planner.plan("memory?", _state(), budget_chars=6)
    assert plan.status == "planned"
    ctx = planner.apply(plan, {"e1": "x"})
    assert ctx.status == "ok"
    assert ctx.text == "[e1] x"


def test_longer_id_needs_proportionally_larger_budget():
    state = _state(entry_id="long-entry-id")
    plan = ObserverPlanner().plan("memory?", state, budget_chars=10)
    assert plan.status == "unknown"
    assert "fits no evidence block" in plan.reason


@pytest.mark.parametrize("budget", [1, 5])
def test_forged_planned_with_impossible_budget_refused(budget):
    with pytest.raises(ValueError):
        ObserverPlan("memory?", ("e1",), (), ("memory", "verifier"),
                     budget, "planned")


def test_forged_planned_with_exact_budget_accepted():
    plan = ObserverPlan("memory?", ("e1",), (), ("memory", "verifier"),
                        6, "planned")
    assert plan.status == "planned"


@pytest.mark.parametrize("ch", ["猫", "犬", "あ", "한"])
def test_single_ideograph_keyword_is_findable(ch):
    plan = ObserverPlanner().plan(
        ch + "?", _state(label=ch, keywords=(ch,)), budget_chars=8_000)
    assert plan.status == "planned"
    assert plan.selected_ids == ("e1",)


@pytest.mark.parametrize("ch", ["a", "я", "7"])
def test_single_latin_cyrillic_digit_stays_noise(ch):
    plan = ObserverPlanner().plan(
        ch + "?", _state(label=ch + " place", keywords=(ch,)),
        budget_chars=8_000)
    assert plan.status == "unknown"
