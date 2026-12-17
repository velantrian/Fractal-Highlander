"""Settlement episode-UUID visual twins in one decision.

Probed 2026-12-16: _clean_uuids folded casefold alone, so "l1"
beside "I1", "O0"/"00", all-Cyrillic "асе" beside Latin "ace",
"log1"/"logl", "data_o"/"data_0" and upper twins В/B, Н/H, Т/T,
Η/H, Μ/M, Ν/N, Ζ/Z attested as two episodes in one settlement
decision (decision_hash included). Same skeleton registries as
Observer/access_gate/config/provenance (cross-script homoglyphs,
upper folded before casefold, same-script l/I/1 and O/0); S/5,
Z/2, B/8, rn/m, cl/d stay distinct, stored ids verbatim, a single
twin-shaped id stays valid.
"""
import pytest

from core.settlement import _clean_uuids, decision_hash

TWIN_PAIRS = (
    ("l1", "I1"),
    ("O0", "00"),
    ("ace", "асе"),          # all-Cyrillic twin
    ("e1", "е1"),            # Cyrillic е
    ("Ox", "Ох"),            # Cyrillic О + х
    ("log1", "logl"),
    ("data_o", "data_0"),
    ("B1", "В1"),            # Cyrillic В
    ("H1", "Н1"),            # Cyrillic Н
    ("T1", "Т1"),            # Cyrillic Т
    ("H1", "Η1"),            # Greek Η
    ("M1", "Μ1"),            # Greek Μ
    ("N1", "Ν1"),            # Greek Ν
    ("Z1", "Ζ1"),            # Greek Ζ
    ("Ep1", "ep1"),          # case control
    ("ep1", "ep1"),          # exact control
)


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_visual_twin_uuids_refused(a, b):
    assert _clean_uuids([a, b]) is None
    with pytest.raises(ValueError, match="uuids must be a list"):
        decision_hash("ingest", "k1", "g1", "contained",
                      None, None, None, [a, b])


def test_distinct_and_singleton_uuids_stay_legal():
    assert _clean_uuids(["ep-a", "ep-b"]) == ["ep-a", "ep-b"]
    assert _clean_uuids(["l1"]) == ["l1"]
    assert _clean_uuids(["асе"]) == ["асе"]
    assert _clean_uuids(["s1", "51", "z1", "21", "b1", "81"]) == \
        ["s1", "51", "z1", "21", "b1", "81"]
    assert _clean_uuids(["rn1", "m1", "cl1", "d1"]) == \
        ["rn1", "m1", "cl1", "d1"]
    assert decision_hash("ingest", "k1", "g1", "contained",
                         None, None, None, ["ep-a", "ep-b"])
