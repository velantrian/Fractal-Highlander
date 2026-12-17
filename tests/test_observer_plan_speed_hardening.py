"""Observer plan() speed hardening (2026-12-16 probe).

plan() over a 512-entry index cost median ~70 ms: every entry was
rebuilt twice (once in plan(), once in EssenceState), token buckets
were rebuilt per entry, essence hits were computed for entries the
question never named, all 512 shapes were identity-keyed to select
twelve, and every label/keyword was re-tokenised on each re-plan.
Now: single rebuild, buckets built once, essence only as tie-break,
lazy shape dedupe, exact-plain entry-token and identity caches.
Warm median ~17 ms on the probe index; selection, routes, twin
dedupe, unknown and forged-mutation refusal unchanged.
"""
import statistics
import time

import pytest

from core.observer import (
    EssenceState, IndexEntry, ObserverPlanner, _identity_key)


def _big_state():
    entries = tuple(
        IndexEntry(f"e{i}", "memory", f"memory place {i} topic{i % 37}",
                   ("memory", f"topic{i % 37}", f"word{i}"), f"src{i}")
        for i in range(512))
    return EssenceState(owner="velan", scope="s",
                        gist="memory gist goal essence",
                        goal="find memory place", index=entries)


def test_selection_routes_excluded_unchanged():
    plan = ObserverPlanner().plan("memory topic7 question", _big_state())
    assert plan.selected_ids == (
        "e118", "e155", "e192", "e229", "e266", "e303",
        "e340", "e377", "e414", "e44", "e451", "e488")
    assert plan.routes == ("memory", "verifier")
    assert plan.status == "planned"
    assert len(plan.excluded_ids) == 500
    assert not set(plan.selected_ids) & set(plan.excluded_ids)


def test_warm_replan_is_fast():
    state, planner = _big_state(), ObserverPlanner()
    planner.plan("memory topic7 question", state)  # warm caches
    times = []
    for _ in range(20):
        start = time.perf_counter()
        planner.plan("memory topic7 question", state)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.05, times


def test_forged_mutation_still_refused():
    state = EssenceState(
        owner="velan", scope="s", gist="gist", goal="goal",
        index=(IndexEntry("a1", "memory", "memory place",
                          ("memory",), "src"),))
    object.__setattr__(state.index[0], "label", "memory\u200bplace")
    with pytest.raises(ValueError):
        ObserverPlanner().plan("memory", state)
    object.__setattr__(state.index[0], "label", "memory place")
    object.__setattr__(state, "gist", "gist\u200b")
    with pytest.raises(ValueError):
        ObserverPlanner().plan("memory", state)


def test_mutated_label_not_served_stale_tokens():
    state = EssenceState(
        owner="velan", scope="s", gist="gist", goal="goal",
        index=(IndexEntry("a1", "memory", "memory place",
                          ("memory",), "src"),))
    planner = ObserverPlanner()
    assert planner.plan("memory", state).status == "planned"
    # Honest relabel via mutation: revalidation passes, and the token
    # cache (keyed by the stored fields) must not keep the old place.
    object.__setattr__(state.index[0], "label", "garden place")
    object.__setattr__(state.index[0], "keywords", ("garden",))
    assert planner.plan("memory", state).status == "unknown"
    assert planner.plan("garden", state).selected_ids == ("a1",)


def test_lazy_dedupe_scans_past_twins_to_diverse():
    twins = tuple(
        IndexEntry(f"t{i}", "memory", "ace memory", ("memory",), "src")
        for i in range(20))
    diverse = IndexEntry("zz", "memory", "memory other",
                         ("memory", "other"), "src2")
    state = EssenceState(owner="velan", scope="s", gist="gist",
                         goal="goal", index=twins + (diverse,))
    plan = ObserverPlanner(max_selected=2).plan("memory question", state)
    assert "zz" in plan.selected_ids
    assert len(plan.selected_ids) == 2


def test_unknown_and_essence_tiebreak_unchanged():
    assert ObserverPlanner().plan(
        "zzzqqq unmatched", _big_state()).status == "unknown"
    tie = EssenceState(
        owner="velan", scope="s", gist="alpha alpha", goal="alpha",
        index=(IndexEntry("essence-fav", "memory", "alpha beta",
                          ("alpha", "beta"), "s1"),
               IndexEntry("question-hit", "memory", "beta gamma",
                          ("beta", "gamma"), "s2")))
    assert ObserverPlanner(max_selected=1).plan(
        "beta gamma", tie).selected_ids == ("question-hit",)


def test_identity_key_subclass_not_cached():
    class ForgedStr(str):
        def __hash__(self):
            return hash("ace")

        def __eq__(self, other):
            return True

    assert _identity_key("ace") == "ace"
    # A subclass claiming to equal "ace" must key by its own text,
    # never read the cached plain identity.
    assert _identity_key(ForgedStr("garden")) == "garden"
    assert _identity_key("ace") == "ace"
