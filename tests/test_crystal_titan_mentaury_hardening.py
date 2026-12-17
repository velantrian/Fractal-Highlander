"""Hardening: Crystal/Titan/Mentaury point contracts (2026-12-17).

Provenance must bind source_id, direct (deserialized) construction must
not smuggle invalid spans/belief, invisible-only text is not identity,
EPR balance is overflow-safe, planner fails closed with ValueError.
"""
import dataclasses
import hashlib

import pytest

from core.crystal_titan_mentaury_contracts import (
    ActiveDoubt, PlanStep, SpanProvenance, epr_active_doubt,
    make_span_provenance, plan_with_budget,
)

SRC = "alpha beta gamma"


def test_relabelled_source_id_fails_verify():
    p = make_span_provenance("doc1", SRC, 6, 10)
    assert p.verify(SRC)
    assert not dataclasses.replace(p, source_id="doc-OTHER").verify(SRC)


@pytest.mark.parametrize("start,end,quote", [(-2, 5, "de"), (True, 2, "a"),
                                             (0, 0, ""), (0, 3, "ab")])
def test_direct_span_construction_validated(start, end, quote):
    with pytest.raises(ValueError):
        SpanProvenance("doc1", start, end, quote,
                       hashlib.sha256(b"abcde").hexdigest(),
                       hashlib.sha256(quote.encode()).hexdigest())


def test_direct_span_bad_hashes_rejected():
    with pytest.raises(ValueError):
        SpanProvenance("doc1", 0, 2, "ab", "XYZ",
                       hashlib.sha256(b"ab").hexdigest())
    with pytest.raises(ValueError):
        SpanProvenance("doc1", 0, 2, "ab",
                       hashlib.sha256(b"ab").hexdigest(), "0" * 64)


@pytest.mark.parametrize("bad", ["\u200b\ufeff", "   ", "\u0301", "", None, 7])
def test_invisible_source_id_rejected(bad):
    with pytest.raises(ValueError):
        make_span_provenance(bad, SRC, 0, 5)


def test_verify_surrogate_source_returns_false_not_raise():
    p = make_span_provenance("doc1", SRC, 6, 10)
    assert p.verify("a\ud800b") is False
    assert p.verify(None) is False
    assert p.verify("   ") is False


def test_huge_int_budget_value_error():
    with pytest.raises(ValueError):
        plan_with_budget([], 10 ** 400)


def test_duplicate_step_names_rejected():
    with pytest.raises(ValueError):
        plan_with_budget([PlanStep("x", 1, 1, 0.5),
                          PlanStep("x", 1, 1, 0.5)], 2)


@pytest.mark.parametrize("bad", [None, "steps", {"x": 1}, 42, [{"name": "x"}]])
def test_planner_bad_steps_value_error(bad):
    with pytest.raises(ValueError):
        plan_with_budget(bad, 1)


@pytest.mark.parametrize("args", [("x", -1, 1, 0.5), ("x", 1, -1, 0.5),
                                  ("x", 1, 1, 1.5), ("\u200b", 1, 1, 0.5),
                                  ("x", 0, 0, 0.5)])
def test_plan_step_direct_construction_validated(args):
    with pytest.raises(ValueError):
        PlanStep(*args)


def test_epr_overflow_balance():
    d = epr_active_doubt("c", 1e308, 1e308, "f", "check")
    assert d.belief == 0.5 and d.doubt >= 0.5 and d.needs_check
    d = epr_active_doubt("c", 1e308, 0, "f", "check")
    assert d.belief == 1.0 and not d.needs_check


@pytest.mark.parametrize("belief,doubt", [(2.0, 0.5), (0.5, -1.0),
                                          (float("nan"), 0.5)])
def test_active_doubt_direct_construction_validated(belief, doubt):
    with pytest.raises(ValueError):
        ActiveDoubt("c", belief, doubt, "f", "k")


def test_invisible_falsifier_rejected():
    with pytest.raises(ValueError):
        epr_active_doubt("c", 1, 0, "\u200b", "check")


def test_honest_paths_still_work():
    p = make_span_provenance("doc1", SRC, 6, 10)
    assert p.quote == "beta" and p.verify(SRC)
    sel, spent, skip = plan_with_budget(
        [PlanStep("cheap", 1, 10, 0.9), PlanStep("pricey", 10, 10, 0.9)],
        budget=2, min_voi=0.1)
    assert [s.name for s in sel] == ["cheap"] and spent == 1 and len(skip) == 1
    d = epr_active_doubt("c", 9, 1, "f", "check")
    assert d.belief == 0.9 and not d.needs_check
