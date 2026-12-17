"""Observer context binding: attestation, identity twins, planner mutation."""
import pytest

from core.observer import (EssenceState, IndexEntry, ObserverContext,
                           ObserverPlan, ObserverPlanner)


def state(index=(), **kw):
    return EssenceState(owner="velan", scope="highlander", gist="Alpha",
                        goal="goal", index=index, **kw)


def test_context_text_bound_to_selected_ids_and_status():
    with pytest.raises(ValueError):  # foreign block attested as ok
        ObserverContext("[b] foreign", ("a",), (), 11, "ok")
    with pytest.raises(ValueError):  # extra forged block
        ObserverContext("[a] x\n[b] y", ("a",), (), 11, "ok")
    with pytest.raises(ValueError):  # truncated with nothing omitted
        ObserverContext("[a] x", ("a",), (), 5, "truncated")
    with pytest.raises(ValueError):  # unknown over complete evidence
        ObserverContext("[a] x", ("a",), (), 5, "unknown")
    with pytest.raises(ValueError):  # selected/omitted case-twin overlap
        ObserverContext("[a] x", ("a",), ("A",), 5, "truncated")
    with pytest.raises(ValueError):  # empty evidence block
        ObserverContext("[a] ", ("a",), (), 4, "ok")
    honest = ObserverContext("[a] x\n  [b] continuation", ("a",), (), 24, "ok")
    assert honest.status == "ok"


def test_plan_must_route_through_verifier_with_budget_and_question():
    with pytest.raises(ValueError):  # forged plan skipping the verifier
        ObserverPlan("q", ("a",), (), ("memory",), 100, "planned")
    with pytest.raises(ValueError):  # planned under a zero budget
        ObserverPlan("q", ("a",), (), ("verifier",), 0, "planned")
    with pytest.raises(ValueError):  # empty question
        ObserverPlan("", ("a",), (), ("verifier",), 100, "planned")
    st = state(index=(IndexEntry("a", "claim", "Alpha", ("alpha",)),))
    plan = ObserverPlanner().plan("alpha", st, budget_chars=0)
    assert plan.status == "unknown" and plan.selected_ids == ()
    assert plan.excluded_ids == ("a",)
    with pytest.raises(ValueError):
        ObserverPlanner().plan("   ", st)


def test_mutated_planner_limit_revalidated_at_use():
    index = tuple(IndexEntry(f"e{i}", "claim", f"Alpha topic{i}",
                             ("alpha", f"t{i}")) for i in range(50))
    planner = ObserverPlanner(max_selected=2)
    planner.max_selected = 10**9
    with pytest.raises(ValueError):
        planner.plan("alpha", state(index=index))
    planner.max_selected = "evil"
    with pytest.raises(ValueError):
        planner.plan("alpha", state(index=index))


def test_nfkc_and_bracket_identity_twins_refused_not_canonicalised():
    for bad in ("ｖelan", "ﬁle", "vela\u0301n", "x]forged", "[x]",
                "../etc", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            IndexEntry(bad, "claim", "Alpha")
    with pytest.raises(ValueError):  # fullwidth owner is not the owner
        EssenceState(owner="ｖelan", scope="s", gist="g", goal="g")
    # Honest Unicode identity still works.
    assert IndexEntry("straße-1", "claim", "Alpha").entry_id == "straße-1"


def test_mutated_state_element_types_fail_closed():
    st = state(index=(IndexEntry("a", "claim", "Alpha", ("alpha",)),))
    object.__setattr__(st, "index", ("evil",))
    with pytest.raises(ValueError):
        ObserverPlanner().plan("alpha", st)
    st = state()
    object.__setattr__(st, "contradictions", ("evil",))
    with pytest.raises(ValueError):
        ObserverPlanner().plan("alpha", st)


def test_question_match_dominates_essence_favourite():
    index = (IndexEntry("q2", "claim", "alpha beta", ("alpha", "beta")),
             IndexEntry("ess", "claim", "alpha gist goal words many",
                        ("alpha", "gist", "goal", "words", "many")))
    st = EssenceState(owner="velan", scope="s",
                      gist="gist goal words many", goal="gist goal",
                      index=index)
    plan = ObserverPlanner(max_selected=1).plan("alpha beta", st)
    assert plan.selected_ids == ("q2",)


def test_essence_goal_and_updated_at_cannot_be_forged_empty_or_garbage():
    with pytest.raises(ValueError):
        state().revise(goal="")
    with pytest.raises(ValueError):
        state().revise(updated_at="not-a-date!!!")
    revised = state().revise(updated_at="2026-12-15T12:47:00+01:00")
    assert revised.updated_at.startswith("2026-12-15")
