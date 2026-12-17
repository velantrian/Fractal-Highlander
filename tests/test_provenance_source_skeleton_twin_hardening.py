"""Provenance derived_source_ids visual-twin double counting.

Probed 2026-12-16: twin spellings were checked by NFKC+casefold
alone, so "l1" beside "I1", "O0"/"00", all-Cyrillic "асе" beside
Latin "ace", "log1"/"logl" and "data_o"/"data_0" were stored as
two independent sources -- one source counted twice as evidence,
the exact inflation the twin check exists to prevent. Same
skeleton registries as Observer/access_gate/config (cross-script
homoglyphs, upper folded before casefold, same-script l/I/1 and
O/0); S/5, Z/2, B/8, rn/m, cl/d stay distinct, stored ids verbatim,
a single twin-shaped id stays valid, exact duplicates dedupe.
"""
import pytest

from core.provenance_persistence import _normalized_metadata, _source_ids

TWIN_PAIRS = (
    ("l1", "I1"),
    ("O0", "00"),
    ("ace", "асе"),          # all-Cyrillic twin
    ("e1", "е1"),            # Cyrillic е
    ("Ox", "Ох"),            # Cyrillic О + х
    ("log1", "logl"),
    ("data_o", "data_0"),
    ("Source1", "source1"),  # case control
)


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_visual_twin_source_ids_refused(a, b):
    with pytest.raises(ValueError, match="twin spellings"):
        _source_ids([a, b])
    with pytest.raises(ValueError, match="twin spellings"):
        _normalized_metadata({"derived_source_ids": [a, b]})


def test_distinct_and_singleton_source_ids_stay_legal():
    assert _source_ids(["src-a", "src-b"]) == ["src-a", "src-b"]
    assert _source_ids(["l1"]) == ["l1"]
    assert _source_ids(["асе"]) == ["асе"]
    assert _source_ids(["s5", "z2", "b8"]) == ["s5", "z2", "b8"]
    assert _source_ids(["rn1", "m1", "cl1", "d1"]) == \
        ["rn1", "m1", "cl1", "d1"]


def test_exact_duplicates_still_dedupe():
    assert _source_ids(["src-a", "src-a"]) == ["src-a"]
