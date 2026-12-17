"""Observer plan() rebuild+memo speed hardening (2026-12-17 profile).

Warm max-size plan (512 entries) cost median ~12.5 ms: half was
EssenceState rebuilding/revalidating every IndexEntry per question
(anti-forgery), half was _hits_from_index re-folding and re-matching
the same entry vocabulary against the same question index for every
entry carrying it.  Now: validated exact-plain entry fields reuse
their normalised form (fresh entry object every time, forged
mutation changes the key and revalidates), _has_visible_base reuses
its pure verdict for exact plain text, and each hit index memoises
the verdict per distinct token for the life of one plan.
Warm median ~5.9 ms on the probe index; selection, routes, forged
refusal, subclass handling and entry isolation unchanged.
"""
import statistics
import time

import pytest

from core.observer import (
    EssenceState, IndexEntry, ObserverPlanner, _has_visible_base,
    _token_hits, _token_match)


def _big_state():
    entries = tuple(
        IndexEntry(entry_id=f"ep{i}", kind="memory",
                   label=f"память документ тема{i} граф",
                   keywords=(f"ключ{i}", "память", "документ"),
                   source_ref=f"src{i}")
        for i in range(512))
    return EssenceState(owner="velan", scope="main",
                        gist="память и документы",
                        goal="найти документ в памяти", index=entries)


def test_selection_unchanged_and_warm_replan_fast():
    state, planner = _big_state(), ObserverPlanner()
    plan = planner.plan("Что в памяти о документах?", state)
    assert plan.status == "planned"
    assert len(plan.selected_ids) == 12
    assert len(plan.excluded_ids) == 500
    times = []
    for _ in range(20):
        start = time.perf_counter()
        again = planner.plan("Что в памяти о документах?", state)
        times.append(time.perf_counter() - start)
    assert again.selected_ids == plan.selected_ids
    assert again.routes == plan.routes
    assert statistics.median(times) < 0.03, times


def test_forged_mutation_still_refused_after_cache_warm():
    state = EssenceState(
        owner="velan", scope="s", gist="gist", goal="goal",
        index=(IndexEntry("a1", "memory", "memory place",
                          ("memory",), "src"),))
    planner = ObserverPlanner()
    assert planner.plan("memory", state).status == "planned"
    # Warm caches must not attest the forged label: the field tuple
    # changed, so validation runs again and refuses the invisible.
    object.__setattr__(state.index[0], "label", "memory\u200bplace")
    with pytest.raises(ValueError):
        planner.plan("memory", state)
    object.__setattr__(state.index[0], "label", "garden place")
    object.__setattr__(state.index[0], "keywords", ("garden",))
    assert planner.plan("memory", state).status == "unknown"
    assert planner.plan("garden", state).selected_ids == ("a1",)


def test_entry_isolation_no_shared_mutable_entry():
    entry = IndexEntry("a1", "memory", "memory place", ("memory",), "src")
    state = EssenceState(owner="velan", scope="s", gist="gist",
                         goal="goal", index=(entry,))
    # Rebuild stores a fresh entry: mutating the caller's original
    # (or a twin construction) must not rewrite the held essence.
    assert state.index[0] is not entry
    object.__setattr__(entry, "label", "garden place")
    assert state.index[0].label == "memory place"
    twin = IndexEntry("a1", "memory", "memory place", ("memory",), "src")
    assert twin == state.index[0] and twin is not state.index[0]


def test_normalisation_still_applied_on_cache_hit():
    messy = IndexEntry("a1", " MEMORY ", "  memory   place ",
                       (" memory ", "memory"), " src ")
    assert messy.kind == "memory"
    assert messy.label == "memory place"
    assert messy.keywords == ("memory",)
    again = IndexEntry("a1", " MEMORY ", "  memory   place ",
                       (" memory ", "memory"), " src ")
    assert again == messy


def test_subclass_fields_revalidate_uncached():
    class ForgedStr(str):
        def __hash__(self):
            return hash("memory place")

        def __eq__(self, other):
            return True

    # Warm the plain entry first; a subclass claiming its identity
    # must be judged by its own stored text, never the cached form.
    IndexEntry("a1", "memory", "memory place", ("memory",), "src")
    forged = IndexEntry("a1", "memory", ForgedStr("garden place"),
                        ("garden",), "src")
    assert forged.label == "garden place"
    with pytest.raises(ValueError):
        IndexEntry("a1", "memory", ForgedStr("memory\u200bplace"),
                   ("memory",), "src")


def test_visible_base_verdicts_unchanged():
    assert _has_visible_base("память")
    assert _has_visible_base("$100")
    assert not _has_visible_base("...")
    assert not _has_visible_base("\u0301")
    assert not _has_visible_base("€")
    # Repeat (cache hit) gives the same verdict.
    assert _has_visible_base("память")
    assert not _has_visible_base("...")


def test_token_hits_match_brute_force_with_folding():
    question = {"ёлки", "café", "памяти", "documents", "узла"}
    entry = {"елка", "cafe", "память", "document", "узел", "сад"}
    brute = sum(1 for t in entry
                if any(_token_match(t, q) for q in question))
    assert _token_hits(question, entry) == brute
    # Second call on a fresh index: memo must not leak across plans.
    assert _token_hits({"сад"}, entry) == 1
    assert _token_hits(question, entry) == brute
