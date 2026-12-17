"""Observer _plain/_plain_id pure-function cache (2026-12-17 probe).

plan() anti-forgery rebuild revalidated all 512 index entries plus
~500 excluded ids on every question: ~74% of a max-size plan
(35 ms min).  _plain/_plain_id are pure, so exact plain strs reuse
the validated result (warm ~13 ms, selection identical).  A str
subclass with forged hash/eq bypasses the cache and is re-checked;
refusals raise on every call; long texts stay uncached.
"""
import statistics
import time

import pytest

from core.observer import (
    EssenceState, IndexEntry, ObserverPlanner, _plain, _plain_id)

_WORDS = ("memory", "graph", "provenance", "verifier", "essence",
          "episode", "память", "граф", "суть", "источник",
          "проверка", "эпизод")


def _big_state():
    entries = []
    for i in range(512):
        kw = tuple(_WORDS[(i + j) % len(_WORDS)] for j in range(6))
        entries.append(IndexEntry(f"e{i:04d}", "memory",
                                  f"place {i} " + " ".join(kw), kw,
                                  f"src{i % 17}"))
    return EssenceState("owner", "scope",
                        "memory graph essence provenance",
                        "answer fast then verify",
                        index=tuple(entries))


def test_warm_replan_fast_and_identical():
    state, planner = _big_state(), ObserverPlanner()
    cold = planner.plan("memory graph provenance verifier?", state)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        warm = planner.plan("memory graph provenance verifier?", state)
        times.append(time.perf_counter() - start)
    assert warm.selected_ids == cold.selected_ids
    assert warm.excluded_ids == cold.excluded_ids
    assert warm.routes == cold.routes and warm.status == "planned"
    assert statistics.median(times) < 0.05, times


def test_subclass_never_reads_or_poisons_cache():
    class ForgedStr(str):
        def __hash__(self):
            return hash("garden")

        def __eq__(self, other):
            return True

    assert _plain("garden") == "garden"          # prime the cache
    # A subclass claiming equality with the cached text is validated
    # on its own bytes and returned as an exact plain str.
    out = _plain(ForgedStr("memory place"))
    assert type(out) is str and out == "memory place"
    with pytest.raises(ValueError):
        _plain(ForgedStr("bad\u200bplace"))
    assert _plain("garden") == "garden"          # cache unpoisoned
    assert _plain_id("e0001") == "e0001"
    out_id = _plain_id(ForgedStr("e0002"))
    assert type(out_id) is str and out_id == "e0002"
    with pytest.raises(ValueError):
        _plain_id(ForgedStr("e\u200b1"))


def test_refusals_raise_every_call_and_long_text_uncached():
    for _ in range(3):
        with pytest.raises(ValueError):
            _plain("bad\u200bplace")
        with pytest.raises(ValueError):
            _plain_id("bad id")
    long_ok = "word " * 200                      # >512 chars
    assert _plain(long_ok, 4_000).startswith("word")
    with pytest.raises(ValueError):
        _plain(long_ok + "\u200b", 4_000)


def test_mutated_entry_after_warm_cache_still_refused():
    state = _big_state()
    planner = ObserverPlanner()
    assert planner.plan("memory graph?", state).status == "planned"
    object.__setattr__(state.index[0], "label", "place\u200b0")
    with pytest.raises(ValueError):
        planner.plan("memory graph?", state)
    object.__setattr__(state.index[0], "entry_id", "e\u200b0000")
    object.__setattr__(state.index[0], "label", "place 0 memory")
    with pytest.raises(ValueError):
        planner.plan("memory graph?", state)
