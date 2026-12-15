"""DEF-11 transfer guard (Titan R3 recheck package, 2026-12-15).

Titan's dedup key once glued different numbers (0,4 == 04, 2,1 == 21).
Highlander's episode fingerprint must never false-merge such pairs:
a missed dedup is safe, a false merge silently deletes knowledge.
"""
import pytest

from core.text_utils import fingerprint


@pytest.mark.parametrize("a,b", [
    ("0,4", "04"),
    ("2,1", "21"),
    ("2–3", "2×3"),
    ("2–3", "2*3"),
    ("2×3", "2*3"),
    ("2**3", "23"),
    ("значение 0,4", "значение 04"),
    ("цена 2,1 млн", "цена 21 млн"),
])
def test_fingerprint_never_glues_different_numbers(a, b):
    assert fingerprint(a) != fingerprint(b)


def test_fingerprint_still_merges_true_duplicates():
    assert fingerprint("  Привет   мир ") == fingerprint("привет мир")
