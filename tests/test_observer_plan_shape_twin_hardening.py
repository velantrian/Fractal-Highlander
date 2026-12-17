"""Observer plan shape-dedupe skeleton twins (2026-12-16 probe).

plan() deduped identical label+keywords+kind+source shapes by casefold
only, while entry_id / contradiction / keyword identity already used
the skeleton _identity_key. One place respelled ace/асе, ep1/epl or
epO/ep0 in label, keywords or source_ref therefore filled two
selection slots and buried a diverse place. Shape identity is now the
same skeleton identity; stored text stays verbatim, readably distinct
shapes (S5/55, burn/bum) stay distinct.
"""
import pytest

from core.observer import EssenceState, IndexEntry, ObserverPlanner


def _entry(eid, label="memory place", kw=("memory",), src="src"):
    return IndexEntry(eid, "memory", label, kw, src)


_DIVERSE = _entry("zz-diverse", label="memory other",
                  kw=("memory", "other"), src="src2")


def _selected(first, second):
    state = EssenceState(owner="velan", scope="s", gist="gist",
                         goal="goal", index=(first, second, _DIVERSE))
    plan = ObserverPlanner(max_selected=2).plan(
        "memory question", state, budget_chars=8000)
    return plan.selected_ids


@pytest.mark.parametrize("first,second", [
    (_entry("a1", label="ace memory"),
     _entry("a2", label="\u0430\u0441\u0435 memory")),
    (_entry("b1", label="epO memory"), _entry("b2", label="ep0 memory")),
    (_entry("c1", label="ep1 memory"), _entry("c2", label="epl memory")),
    (_entry("d1", kw=("memory", "ep1")), _entry("d2", kw=("memory", "epl"))),
    (_entry("e1", kw=("memory", "ace")),
     _entry("e2", kw=("memory", "\u0430\u0441\u0435"))),
    (_entry("f1", src="src1"), _entry("f2", src="srcl")),
    (_entry("g1", src="ace"), _entry("g2", src="\u0430\u0441\u0435")),
])
def test_twin_shape_is_one_place(first, second):
    selected = _selected(first, second)
    assert "zz-diverse" in selected
    assert len(selected) == 2
    assert not {first.entry_id, second.entry_id} <= set(selected)


@pytest.mark.parametrize("first,second", [
    (_entry("h1", label="S5 memory"), _entry("h2", label="55 memory")),
    (_entry("i1", label="burn memory"), _entry("i2", label="bum memory")),
    (_entry("k1", label="memory place", src="src-a"),
     _entry("k2", label="memory place", src="src-b")),
])
def test_distinct_shapes_stay_distinct(first, second):
    assert set(_selected(first, second)) == {first.entry_id, second.entry_id}


def test_exact_repeat_still_dedupes_and_text_verbatim():
    first = _entry("j1", label="ace memory")
    second = _entry("j2", label="ace memory")
    assert "zz-diverse" in _selected(first, second)
    assert first.label == "ace memory"
