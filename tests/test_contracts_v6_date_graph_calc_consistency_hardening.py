"""contracts_v6: impossible dates, self/cyclic supersession, forged calc traces.

A provenance date that no calendar contains (2026-02-31, 24:00, +99:99)
attested as a real source moment; a span could supersede/be related to
itself or form a 2-cycle; a CalcTrace could bind one variable name twice
or list a bound ref as a missing sibling. Honest spellings stay legal.
"""
import pytest

from core.contracts_v6 import CalcTrace, ReadSpanOutput, SearchHit


def _hit(date):
    return SearchHit("SRC-001", "snippet", date, "primary", False, 1)


@pytest.mark.parametrize("date", [
    "2026-02-31", "2023-02-29", "2026-04-31", "2026-06-31",
    "0000-01-01", "2026-12-16T99:99", "2026-12-16T24:00",
    "2026-12-16T23:60", "2026-12-16T23:59:60",
    "2026-12-16T12:00+99:99", "2026-12-16T12:00+24:00",
    "2026-12-16T12:00+14:60", "2026-12-16T12:00-24:00",
    "2026-02-29T12:00Z",
])
def test_impossible_dates_refused(date):
    with pytest.raises(ValueError):
        _hit(date)
    with pytest.raises(ValueError):
        ReadSpanOutput("SRC-001", date, "primary", False, False, ())


@pytest.mark.parametrize("date", [
    "", "2024-02-29", "2026-12-16", "2026-12-16T23:59:59.123456Z",
    "2026-12-16 12:00+0300", "2026-12-16T12:00+14:00",
    "2026-12-16T12:00-12:00", "0001-01-01", "9999-12-31",
])
def test_honest_dates_kept(date):
    assert _hit(date).date == date


def _span(**kw):
    return ReadSpanOutput("SRC-001", "", "primary", False, False, (), **kw)


@pytest.mark.parametrize("kw", [
    {"superseded_by_src_ids": ("SRC-001",)},
    {"related_conflict_src_ids": ("SRC-001",)},
    {"superseded_by_src_ids": ("SRC-002", "SRC-001")},
    # 2-cycle: SRC-001 supersedes SRC-002 and is superseded by it
    {"supersedes_src_id": "SRC-002", "superseded_by_src_ids": ("SRC-002",)},
])
def test_self_and_cyclic_supersession_refused(kw):
    with pytest.raises(ValueError):
        _span(**kw)


def test_honest_version_graph_kept():
    out = _span(supersedes_src_id="SRC-002",
                superseded_by_src_ids=("SRC-003",),
                related_conflict_src_ids=("SRC-002", "SRC-004"))
    assert out.superseded_by_src_ids == ("SRC-003",)


def test_calc_duplicate_bound_name_refused():
    with pytest.raises(ValueError):
        CalcTrace("CALC-01", "a+a",
                  (("a", "SRC-001:S1", "1", "count"),
                   ("a", "SRC-001:S2", "2", "count")), "3", "count", True)


def test_calc_missing_sibling_already_bound_refused():
    with pytest.raises(ValueError):
        CalcTrace("CALC-01", "a",
                  (("a", "SRC-001:S1", "1", "count"),),
                  "", "count", True, ("SRC-001:S1",))


def test_calc_honest_trace_kept():
    trace = CalcTrace("CALC-01", "a+b",
                      (("a", "SRC-001:S1", "1", "count"),
                       ("b", "SRC-001:S2", "2", "count")),
                      "", "count", True, ("SRC-001:S3",))
    assert trace.missing_sibling_refs == ("SRC-001:S3",)
    # compare result with a non-bool expected unit is the honest agent flow
    ok = CalcTrace("CALC-02", "a<=b",
                   (("a", "SRC-001:S1", "1", "count"),
                    ("b", "SRC-001:S2", "2", "count")), "true", "count", True)
    assert ok.result_value == "true"
