"""Observer: invisible twins, forged routes, EqStr evidence keys."""
import pytest

from core.observer import (Contradiction, EssenceState, IndexEntry,
                           ObserverPlan, ObserverPlanner)


@pytest.mark.parametrize("bad", ["a\ue000", "a\ufdd0", "a\ufffc", "a\u2800",
                                 "a\U000f0000", "a\ufffe", "..", "."])
def test_invisible_and_dot_ids_rejected(bad):
    with pytest.raises(ValueError):
        IndexEntry(bad, "memory", "Alpha")


def test_blank_label_and_empty_topic_rejected():
    with pytest.raises(ValueError):
        IndexEntry("a", "memory", "\u2800")
    with pytest.raises(ValueError):
        Contradiction("", ("one", "two"))
    with pytest.raises(ValueError):
        Contradiction("\u2800", ("one", "two"))


def test_forged_routes_rejected():
    for routes in [("admin_delete", "verifier"), ("x\ny", "verifier"),
                   ("Verifier",)]:
        with pytest.raises(ValueError):
            ObserverPlan("q?", ("a",), (), routes, 100, "planned")
    plan = ObserverPlan("q?", ("a",), (), ("memory", "verifier"), 100,
                        "planned")
    assert plan.routes == ("memory", "verifier")


def test_future_updated_at_rejected():
    with pytest.raises(ValueError):
        EssenceState("velan", "s", "gist", "goal",
                     updated_at="2999-01-01")
    ok = EssenceState("velan", "s", "gist", "goal",
                      updated_at="2026-12-15T12:00:00+01:00")
    assert ok.updated_at.startswith("2026-12-15")


def test_eqstr_key_cannot_deliver_foreign_evidence():
    class EqStr(str):
        def __hash__(self):
            return hash("a")

        def __eq__(self, other):
            return True

    plan = ObserverPlan("q?", ("a",), (), ("verifier",), 1000, "planned")
    ctx = ObserverPlanner().apply(plan, {EqStr("evil"): "foreign evidence"})
    assert ctx.status == "unknown"
    assert ctx.selected_ids == ()
    assert "foreign" not in ctx.text
    ctx = ObserverPlanner().apply(plan, {"a": "real evidence"})
    assert ctx.status == "ok"
    assert ctx.text == "[a] real evidence"


def test_oversized_lines_dict_rejected():
    plan = ObserverPlan("q?", ("a",), (), ("verifier",), 1000, "planned")
    with pytest.raises(ValueError):
        ObserverPlanner().apply(plan, {str(i): "x" for i in range(4097)})
