"""Experimental Observer: essence state + planner vs plain retrieve."""
import pytest

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation
from core.observer import (Contradiction, EssenceState, IndexEntry,
                           ObserverPlanner)


def make_state(n_distractors=100):
    index = [
        IndexEntry("alpha-budget", "claim", "Alpha budget reserve",
                   ("alpha", "budget", "reserve"), "doc:alpha"),
        IndexEntry("graph-main", "subgraph", "Main graph route nodes",
                   ("graph", "route", "nodes"), "ladybug:main"),
    ]
    index += [IndexEntry(f"noise-{i}", "document", f"Noise topic {i}",
                         (f"noise{i}", "unrelated"), f"doc:noise{i}")
              for i in range(n_distractors)]
    return EssenceState(
        owner="velan", scope="highlander", gist="Alpha budget and graph route",
        goal="answer from evidence, not from everything",
        index=tuple(index), open_questions=("observer effect?",),
        provenance=("idea:velan-2026-12-15",))


def lines_for(state):
    lines = {e.entry_id: f"{e.label} unrelated filler text " * 5
             for e in state.index}
    lines["alpha-budget"] = "Alpha budget is 40 euros. Alpha reserve is 2 euros."
    lines["graph-main"] = "Graph route A-B-C exists. Edge A-B weight 1. Edge B-C weight 2."
    return lines


def test_observer_selects_small_context_from_long_noise():
    state, lines = make_state(200), None
    lines = lines_for(state)
    planner = ObserverPlanner()
    plan = planner.plan("What is the Alpha budget reserve?", state,
                        budget_chars=2_000)
    ctx = planner.apply(plan, lines)
    baseline = "\n".join(lines.values())
    assert plan.status == "planned"
    assert "alpha-budget" in ctx.selected_ids
    assert ctx.chars < len(baseline) / 20
    result = verify_with_derivation("The Alpha total is 42 euros.", ctx.text)
    assert result.status is AnswerStatus.CONFIRMED


def test_observer_graph_question_routes_to_operator():
    state = make_state(10)
    plan = ObserverPlanner().plan("Find the graph route through nodes", state)
    assert "graph_operator" in plan.routes
    assert "graph-main" in plan.selected_ids
    assert "verifier" in plan.routes


def test_observer_unknown_when_essence_has_no_place_to_look():
    plan = ObserverPlanner().plan("Quantum chromodynamics lattice spacing",
                                  make_state(10))
    assert plan.status == "unknown"
    assert plan.selected_ids == ()


def test_observer_missing_planned_evidence_is_unknown_not_complete():
    state = make_state(0)
    planner = ObserverPlanner()
    plan = planner.plan("Alpha budget reserve", state)
    ctx = planner.apply(plan, {})
    assert ctx.status == "unknown"
    assert ctx.selected_ids == ()


def test_essence_revise_versions_and_keeps_contradictions():
    state = make_state(0)
    revised = state.revise(
        gist="Alpha budget, graph route, observer experiment",
        add_contradictions=(Contradiction(
            "personality", ("preset", "growth from small"), "velan"),),
        add_provenance=("test:observer-v1",))
    assert revised.version == state.version + 1
    assert revised.contradictions[0].positions == ("preset", "growth from small")
    assert state.contradictions == ()


def test_observer_rejects_subclass_forgery_and_scope_noise():
    class EvilStr(str):
        pass

    with pytest.raises(ValueError):
        EssenceState(owner=EvilStr("velan"), scope="x", gist="g", goal="g",
                     index=(object(),))
    with pytest.raises(ValueError):
        IndexEntry("x", "claim", "label", keywords="alpha")
    with pytest.raises(ValueError):
        ObserverPlanner(max_selected=True)


def test_observer_vs_plain_retrieve_numbers():
    """Deterministic comparison: target recall, context size, false confirms."""
    state = make_state(500)
    lines = lines_for(state)
    planner = ObserverPlanner()
    questions = ["Alpha budget reserve total", "graph route nodes"]
    targets = ["alpha-budget", "graph-main"]
    observer_hits = baseline_hits = 0
    observer_chars = baseline_chars = 0
    false_observer = false_baseline = 0
    for question, target in zip(questions, targets):
        plan = planner.plan(question, state, budget_chars=2_000)
        ctx = planner.apply(plan, lines)
        baseline = "\n".join(lines.values())
        observer_hits += target in ctx.selected_ids
        baseline_hits += target in lines
        observer_chars += ctx.chars
        baseline_chars += len(baseline)
        distorted = "The Alpha total is 999 euros."
        false_observer += verify_with_derivation(distorted, ctx.text).confirmed
        false_baseline += verify_with_derivation(distorted, baseline).confirmed
    assert observer_hits == baseline_hits == 2
    assert observer_chars < baseline_chars / 50
    assert false_observer == false_baseline == 0
