"""Observer same-script homoglyph skeleton (2026-12-16 probe).

Cross-script twins already folded in dedupe identity, but "l1" /
"I1" / "11" and "O0" / "00" attested two visually identical places
in one index, and selected "l1" beside excluded "I1" hid the
overlap. Only classic l/I/1 and O/0 fold; S/5, Z/2, B/8 and rn/m
stay distinct, stored text stays verbatim.
"""
import pytest

from core.observer import EssenceState, IndexEntry, ObserverPlan


def _entry(entry_id):
    return IndexEntry(entry_id, "document", f"label {entry_id}",
                      ("kw",), "src")


def _state(ids):
    return EssenceState(owner="velan", scope="s", gist="g", goal="goal",
                        index=tuple(_entry(i) for i in ids))


@pytest.mark.parametrize("ids", [
    ("l1", "I1"), ("l1", "11"), ("I1", "11"), ("O0", "00"),
    ("o1", "01"), ("і1", "l1"), ("ο0", "00"), ("І1", "11"),
])
def test_same_script_twin_index_ids_refused(ids):
    with pytest.raises(ValueError, match="duplicate index entry_id"):
        _state(ids)


@pytest.mark.parametrize("selected,excluded", [
    ("l1", "I1"), ("O0", "00"), ("11", "l1"),
])
def test_selected_excluded_twin_overlap_refused(selected, excluded):
    with pytest.raises(ValueError, match="overlap"):
        ObserverPlan(question="q?", selected_ids=(selected,),
                     excluded_ids=(excluded,),
                     routes=("memory", "verifier"), budget_chars=100,
                     status="planned")


@pytest.mark.parametrize("ids", [
    ("S5", "55"), ("Z2", "22"), ("B8", "88"), ("rn", "m"),
    ("e1", "e2"), ("doc-l", "doc-2"),
])
def test_readably_distinct_ids_stay_distinct(ids):
    state = _state(ids)
    assert [e.entry_id for e in state.index] == list(ids)


def test_stored_text_verbatim():
    state = _state(("l1", "O0"))
    assert [e.entry_id for e in state.index] == ["l1", "O0"]
