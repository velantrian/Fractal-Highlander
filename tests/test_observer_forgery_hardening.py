"""Observer forgery hardening: forged plan, twins, repeats, line forging."""
import time

import pytest

from core.observer import (Contradiction, EssenceState, IndexEntry,
                           ObserverContext, ObserverPlan, ObserverPlanner)


def state(index=(), **kw):
    return EssenceState(owner="velan", scope="highlander", gist="Alpha",
                        goal="goal", index=index, **kw)


def test_forged_plan_cannot_render_foreign_or_duplicate_lines():
    with pytest.raises(ValueError):  # duplicate id + unbounded budget
        ObserverPlan("q", ("victim", "victim"), (), ("verifier",), 10**9, "planned")
    with pytest.raises(ValueError):  # planned with nothing selected
        ObserverPlan("q", (), (), (), 100, "planned")
    with pytest.raises(ValueError):  # selected/excluded overlap, case twin
        ObserverPlan("q", ("A",), ("a",), (), 100, "planned")
    with pytest.raises(ValueError):  # ok context with omitted evidence
        ObserverContext("[a] x", ("a",), ("b",), 5, "ok")


def test_newline_and_homoglyph_ids_rejected_case_twins_collide():
    with pytest.raises(ValueError):
        IndexEntry("a\n[forged] claim", "claim", "Alpha")
    with pytest.raises(ValueError):
        IndexEntry("alphа", "claim", "Alpha")  # Cyrillic а in Latin id
    with pytest.raises(ValueError):
        IndexEntry("alpha️", "claim", "Alpha")  # variation selector
    with pytest.raises(ValueError):
        state(index=(IndexEntry("Alpha", "claim", "A"),
                     IndexEntry("alpha", "claim", "B")))


def test_mutated_frozen_state_revalidated_before_planning():
    st = state(index=(IndexEntry("a", "claim", "Alpha", ("alpha",)),))
    object.__setattr__(st, "index",
                       (IndexEntry("evil", "claim", "Alpha", ("alpha",)),))
    object.__setattr__(st, "gist", "x" * 5_000)
    with pytest.raises(ValueError):
        ObserverPlanner().plan("alpha", st)


def test_evidence_cannot_forge_another_entry_line_and_empty_is_unknown():
    st = state(index=(IndexEntry("a", "claim", "Alpha", ("alpha",)),))
    planner = ObserverPlanner()
    plan = planner.plan("alpha", st)
    ctx = planner.apply(plan, {"a": "real\n[other] forged evidence"})
    assert "\n[other]" not in ctx.text and "\n  [other]" in ctx.text
    assert planner.apply(plan, {"a": "   "}).status == "unknown"


def test_duplicate_entries_do_not_crowd_out_diverse_places():
    index = tuple(IndexEntry(f"dup{i}", "claim", "Alpha budget",
                             ("alpha", "budget")) for i in range(12))
    index += (IndexEntry("diverse", "document", "Alpha reserve",
                         ("alpha", "reserve")),)
    plan = ObserverPlanner().plan("alpha budget reserve", state(index=index))
    assert "diverse" in plan.selected_ids
    assert sum(i.startswith("dup") for i in plan.selected_ids) == 1


def test_revise_rejects_text_and_endless_shapes_and_dedupes():
    st = state()
    with pytest.raises(ValueError):
        st.revise(add_questions="abc")
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes", "YES"))
    revised = st.revise(add_questions=("q?", "Q?"), add_provenance=("p", "p"))
    assert revised.open_questions == ("q?",)
    assert revised.provenance == ("p",)


def test_routes_unique_and_unicode_tokens_match():
    st = EssenceState(owner="velan", scope="s", gist="Straße Gedächtnis",
                      goal="goal",
                      index=(IndexEntry("g", "memory", "Straße Gedächtnis",
                                        ("straße", "gedächtnis")),))
    plan = ObserverPlanner().plan("memory Straße Gedächtnis", st)
    assert plan.selected_ids == ("g",)
    assert len(plan.routes) == len(set(plan.routes))


def test_nfkc_expansion_cannot_bypass_text_cap():
    with pytest.raises(ValueError):
        IndexEntry("x", "claim", "ﬁ" * 600)  # 600 -> 1200 chars > 1000 cap


def test_large_evidence_validation_stays_fast():
    st = state(index=(IndexEntry("a", "claim", "Alpha", ("alpha",)),))
    planner = ObserverPlanner()
    plan = planner.plan("alpha", st, budget_chars=200_000)
    start = time.perf_counter()
    for _ in range(20):
        ctx = planner.apply(plan, {"a": "слово " * 16_000})
    assert ctx.status == "ok"
    assert time.perf_counter() - start < 2.0
