"""Hostile __class__ rows must not escape erasure_dry_run classification.

2026-12-17 probe: 21/25 — a row whose __class__ property raises
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped every
raw isinstance site (_get, _snapshot_map, aggregates, _details)
verbatim. Fixed with the _isinstance_safe mirror (core/dedupe_review)
at all 20 sites plus fake-dict guards on dict.get/dict.items.
"""
import pytest

from core import erasure_dry_run as m

SECRET = "SECRET-LEAK-0735"


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _fake_dict():
    class F:
        @property
        def __class__(self):
            return dict
    return F()


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


@pytest.mark.parametrize("exc", EXCS)
def test_get_hostile_row_is_malformed_not_leak(exc):
    assert m._get(_hostile(exc), "grp") is None


@pytest.mark.parametrize("exc", EXCS)
def test_snapshot_map_hostile_is_no_evidence(exc):
    assert m._snapshot_map(_hostile(exc)) == {}


@pytest.mark.parametrize("exc", EXCS)
def test_aggregates_count_hostile_as_malformed(exc):
    h = _hostile(exc)
    assert m._count_rows([h], ("grp",)) == []
    assert m._aggregate_malformed([h]) == 1
    assert m._aggregate_total([h]) == 0
    assert m._first_count([h]) is None


@pytest.mark.parametrize("exc", EXCS)
def test_details_hostile_rows_skipped(exc):
    h = _hostile(exc)
    out = m._details([h], [h], [h], [h], 10)
    assert out["LEGACY_FLAG_NOT_MIGRATED"]["objects"] == []
    assert out["TOMBSTONE_WITHOUT_SEED"]["objects"] == []


def test_fake_dict_does_not_crash_report_helpers():
    f = _fake_dict()
    assert m._get(f, "grp") is None
    assert m._snapshot_map(f) == {}
    assert m._first_count([f]) is None


def test_honest_rows_unchanged():
    row = {"grp": "personal", "n": 3, "c": 2}
    assert m._get(row, "grp") == "personal"
    assert m._snapshot_map({"u1": "pure"}) == {"u1": "pure"}
    assert m._aggregate_total([row]) == 3
    assert m._aggregate_malformed([row]) == 0
    assert m._first_count([row]) == 2
    assert m._count_rows([row], ("grp",)) == [{"grp": "personal", "n": 3}]
