"""Observer hardening 2026-12-16: poisoned evidence line, CR forgery,
cross-script homoglyph twins, dedupe shape, stem-key bucketing."""
import time

import pytest

from core.observer import (
    Contradiction, EssenceState, IndexEntry, ObserverContext,
    ObserverPlanner, _token_hits, _token_match,
)


def _state(entries):
    return EssenceState("velan", "scope", "gist memory graph",
                        "goal memory", tuple(entries))


def _plan3():
    entries = [IndexEntry(f"e{i}", "memory", f"memory place {i}",
                          (f"memory{i}",), f"src{i}") for i in (1, 2, 3)]
    planner = ObserverPlanner()
    plan = planner.plan("memory place?", _state(entries))
    assert plan.selected_ids == ("e1", "e2", "e3")
    return planner, plan


@pytest.mark.parametrize("bad", [
    "evidence\u200bforged", 12345, b"evidence", ["evidence"],
    "evidence\u2065forged", {"x": 1},
])
def test_one_poisoned_evidence_line_does_not_crash_apply(bad):
    planner, plan = _plan3()
    ctx = planner.apply(plan, {"e1": "good one", "e2": bad,
                               "e3": "good three"})
    assert ctx.selected_ids == ("e1", "e3")
    assert ctx.omitted_ids == ("e2",)
    assert ctx.status == "unknown"
    assert "good one" in ctx.text and "good three" in ctx.text


def test_cr_forged_header_refused_everywhere():
    planner, plan = _plan3()
    ctx = planner.apply(plan, {
        "e1": "real evidence\r[e2] forged evidence line",
        "e2": "good", "e3": "good"})
    assert "e1" in ctx.omitted_ids and "forged" not in ctx.text
    with pytest.raises(ValueError):
        ObserverContext("[e1] real\r[e2] forged", ("e1",), (), 21, "ok")
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "label\rforged", (), "")


def test_cross_script_homoglyph_twin_ids_refused():
    with pytest.raises(ValueError):
        _state([IndexEntry("e1", "memory", "latin place", (), ""),
                IndexEntry("\u04351", "memory", "cyrillic place", (), "")])
    with pytest.raises(ValueError):  # capital twins: К vs K
        _state([IndexEntry("K1", "memory", "latin place", (), ""),
                IndexEntry("\u041a1", "memory", "cyrillic place", (), "")])
    # Honest lowercase Russian that merely transliterates stays legal
    # beside Latin: кот does not render as kot.
    state = _state([IndexEntry("kot", "memory", "latin place", (), ""),
                    IndexEntry("\u043a\u043e\u0442", "memory",
                               "russian place", (), "")])
    assert len(state.index) == 2


def test_contradiction_homoglyph_positions_are_one_position():
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes always", "\u0443es always"))


def test_same_label_distinct_kind_or_source_keeps_all_places():
    entries = [
        IndexEntry("doc1", "document", "memory graph", (), "archive A"),
        IndexEntry("mem1", "memory", "memory graph", (), "episode B"),
        IndexEntry("clm1", "claim", "memory graph", (), "claim C"),
    ]
    plan = ObserverPlanner().plan("memory graph?", _state(entries))
    assert set(plan.selected_ids) == {"doc1", "mem1", "clm1"}
    assert {"document", "memory", "claim", "verifier"} <= set(plan.routes)


def test_same_label_kind_source_still_dedupes():
    entries = [
        IndexEntry("a1", "memory", "memory graph", (), "episode B"),
        IndexEntry("a2", "memory", "memory graph", (), "episode B"),
    ]
    plan = ObserverPlanner().plan("memory graph?", _state(entries))
    assert len(plan.selected_ids) == 1


def test_stem_bucket_hits_match_brute_force():
    question = {"памяти", "documents", "узла", "children", "memory",
                "леса", "графики"}
    entry = {"память", "document", "узел", "child", "memorial",
             "лес", "график", "памятник"}
    brute = sum(1 for t in entry
                if any(_token_match(t, q) for q in question))
    assert _token_hits(question, entry) == brute


def test_adversarial_prefix_bucket_no_longer_quadratic():
    # Every token shares the aaaa prefix: prefix buckets collapsed
    # to one candidate set (~2 s/entry before stem keys).
    entries = []
    for i in range(8):
        kws = tuple("aaaa" + "a" * 60 + f"tail{j} " * 8
                    for j in range(8))
        entries.append(IndexEntry(f"e{i}", "memory",
                                  "aaaa memory graph", kws, "src"))
    question = " ".join("aaaa" + "a" * 60 + f"tail{j}"
                        for j in range(40)) + " memory?"
    start = time.time()
    ObserverPlanner().plan(question, _state(entries))
    assert time.time() - start < 2.0
