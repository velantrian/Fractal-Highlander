"""Visual-twin labels/count keys in core.types (2026-12-16 probe).

source_ids ["l1", "I1"], ["O0", "00"], Latin "ace" beside Cyrillic
"асе" and failed_scopes ["Wife", "wife"] attested two visually
identical sources/scopes in one receipt; counts keys "l1"/"I1"
split one partition. The within-label mixed-script check cannot
see across labels. Exact repeats keep deduping; distinct twin
spellings are refused at the strict boundary and dropped
fail-soft (first wins) in the carrier sanitizer.
"""
import pytest

from core.types import _clean_counts, _clean_labels, _sanitize_sources

CYR_ACE = "\u0430\u0441\u0435"  # асе, renders as Latin ace
CYR_VE = "\u0412"  # В, renders as Latin B


@pytest.mark.parametrize("values", [
    ["l1", "I1"], ["I1", "l1"], ["O0", "00"], ["o1", "01"],
    ["ace", CYR_ACE], [CYR_VE + "1", "B1"], ["Wife", "wife"],
    ["personal", "PERSONAL"], ["\u0456d", "id"],  # Cyrillic і
])
def test_twin_labels_refused(values):
    with pytest.raises(ValueError):
        _clean_labels(values, name="source_ids")


@pytest.mark.parametrize("values", [
    {"l1": 1, "I1": 2}, {"Episodes": 1, "episodes": 2},
    {"ace": 1, CYR_ACE: 2}, {"O0": 1, "00": 2},
])
def test_twin_count_keys_refused(values):
    with pytest.raises(ValueError):
        _clean_counts(values, name="source_counts")


def test_exact_repeats_still_dedupe():
    assert _clean_labels(["ep-1", "ep-1"], name="source_ids") == ["ep-1"]


def test_honest_distinct_labels_stay():
    values = ["o1", "x1", "S5", "Z2", "B8", "rn", "m",
              "\u043f\u0430\u043c\u044f\u0442\u044c memory", "caf\u00e9"]
    assert _clean_labels(values, name="source_ids") == values
    assert _clean_counts({"episodes": 3, "entities": 2},
                         name="source_counts") == {"episodes": 3,
                                                    "entities": 2}


def test_single_twin_shaped_label_stays_valid():
    assert _clean_labels(["l1"], name="source_ids") == ["l1"]
    assert _clean_labels(["O0"], name="source_ids") == ["O0"]


def test_carrier_sanitizer_drops_later_twin_first_wins():
    assert _sanitize_sources({"l1": 3, "I1": 9, "episodes": 2}) == \
        {"l1": 3, "episodes": 2}
    assert _sanitize_sources({"ace": 1, CYR_ACE: 2}) == {"ace": 1}
