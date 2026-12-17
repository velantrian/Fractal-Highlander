"""Memory-lifecycle candidate-UUID visual twins in one plan.

Probed 2026-12-16: _identity_key folded casefold + a lower-case
skeleton only, so "l1" beside "I1", "O0"/"00", "log1"/"logl",
"data_o"/"data_0" and upper Greek twins Η/H, Μ/M, Ν/N, Ζ/Z planned
as two candidates (one candidate counted twice as new evidence).
Same skeleton registries as Observer/access_gate/config/provenance/
settlement (cross-script homoglyphs, upper folded before casefold,
same-script l/I/1 and O/0); S/5, Z/2, B/8, rn/m, cl/d stay distinct,
stored ids verbatim, a single twin-shaped id stays valid.
"""
import pytest

from core.memory_lifecycle import plan_consolidation

TWIN_PAIRS = (
    ("l1", "I1"),
    ("O0", "00"),
    ("log1", "logl"),
    ("data_o", "data_0"),
    ("H1", "Η1"),            # Greek Η
    ("M1", "Μ1"),            # Greek Μ
    ("N1", "Ν1"),            # Greek Ν
    ("Z1", "Ζ1"),            # Greek Ζ
    ("B1", "В1"),            # Cyrillic В (already folded, control)
    ("ace", "асе"),          # all-Cyrillic twin (control)
    ("Ep1", "ep1"),          # case control
    ("ep1", "ep1"),          # exact control
)


def _blockers(plan, index):
    return plan["candidates"][index]["explanation"]["blockers"]


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_visual_twin_candidates_dedupe(a, b):
    plan = plan_consolidation([{"uuid": a}, {"uuid": b}])
    assert plan["candidates"][0]["uuid"] == a
    assert plan["candidates"][1]["uuid"] == b
    assert any("duplicate uuid in plan" in blocker
               for blocker in _blockers(plan, 1))


def test_distinct_and_singleton_candidates_stay_legal():
    plan = plan_consolidation(
        [{"uuid": u} for u in
         ("ep-a", "ep-b", "s1", "51", "z1", "21", "b1", "81",
          "rn1", "m1", "cl1", "d1")])
    assert all(not any("duplicate uuid" in blocker
                       for blocker in _blockers(plan, i))
               for i in range(len(plan["candidates"])))
    for single in ("l1", "асе", "Η1"):
        plan = plan_consolidation([{"uuid": single}])
        assert plan["candidates"][0]["uuid"] == single
        assert not any("duplicate uuid" in blocker
                       for blocker in _blockers(plan, 0))
