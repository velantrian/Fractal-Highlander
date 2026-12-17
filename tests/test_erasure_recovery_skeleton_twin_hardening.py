"""Skeleton-twin identity in erasure_recovery (probe 2026-12-16).

Identity was exact everywhere: erasing "log1" left twin "logl"
admissible through the tombstone, a child derived_from the twin
spelling survived erase_fact with leak_after=() attested, rebuild
kept twin-parent descendants, and twin trace_ids coexisted.
S/5, Z/2, B/8 stay distinct; singleton twin-shaped ids stay valid.
"""
import pytest

from core.erasure_recovery import (
    Trace, TombstoneRegistry, audit_recovery, erase_fact)

PAIRS = [("l1", "I1"), ("O0", "00"), ("log1", "logl"),
         ("data_o", "data_0"), ("ace", "асе"), ("B1", "В1"),
         ("H1", "Η1"), ("Target", "target")]


@pytest.mark.parametrize("a,b", PAIRS)
def test_twin_trace_ids_refused(a, b):
    with pytest.raises(ValueError):
        erase_fact([Trace(a, "text", "x"), Trace(b, "text", "y")], "zz")


@pytest.mark.parametrize("a,b", PAIRS)
def test_child_derived_from_twin_removed(a, b):
    report = erase_fact(
        [Trace(a, "text", "secret"),
         Trace("child", "derived", "clean", derived_from=(b,))], a)
    assert report.removed_ids == (a, "child")
    assert report.remaining == ()
    assert report.leak_after == ()


@pytest.mark.parametrize("a,b", PAIRS)
def test_tombstone_refuses_twin_id_and_derived(a, b):
    registry = TombstoneRegistry()
    registry.erase(a)
    assert registry.admit(Trace(b, "text", "clean")) is False
    assert registry.admit(
        Trace("kid", "derived", "clean", derived_from=(b,))) is False
    assert registry.rebuild(
        [Trace("kid2", "derived", "clean", derived_from=(b,))]) == ()


def test_derived_from_twin_duplicates_refused():
    with pytest.raises(ValueError):
        Trace("t", "derived", "x", derived_from=("l1", "I1"))


def test_audit_counts_twin_of_target():
    traces = [Trace("logl", "text", "x")]
    assert audit_recovery(traces, "log1") == ("logl",)


def test_honest_distinct_and_singleton_stay_valid():
    report = erase_fact(
        [Trace("log1", "text", "s"),
         Trace("kid", "derived", "c", derived_from=("log1",)),
         Trace("s5", "text", "honest"),
         Trace("55", "text", "honest2"),
         Trace("z2", "text", "honest3"),
         Trace("22", "text", "honest4")], "log1")
    assert report.removed_ids == ("log1", "kid")
    assert [t.trace_id for t in report.remaining] == \
        ["s5", "55", "z2", "22"]
    registry = TombstoneRegistry()
    registry.erase("log1")
    assert registry.admit(Trace("s5", "text", "clean")) is True
    assert registry.admit(Trace("log1", "text", "clean")) is False
