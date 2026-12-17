"""RoutePlan mutation + finite-but-huge timeout hardening.

Probed 2026-12-16: the constructor refused inf/negative budgets, but
object.__setattr__ on an honest frozen plan turned recall_timeout_floor
into inf (recall_timeout returned inf -- the fast route hangs) or the
cap into -5 (recall instantly killed), a bare object.__new__ plan
answered from class-level defaults, and finite-but-astronomical values
(llm_timeout_seconds=10**12) passed "> 0 and finite" while hanging the
route just as surely as inf. A huge exact int (10**10000) crashed the
shared number check with OverflowError instead of a refused contract
value. Bounds now match the consumers (provider timeout <= 600s in
core.llm, recall config <= 30s) and recall_timeout revalidates at use.
"""
import math

import pytest

from core.adaptive_answer import Route, RoutePlan, route_plan

_BASE = dict(reasoning_effort="none", context_tokens=2000)


@pytest.mark.parametrize("kw", [
    dict(llm_timeout_seconds=601.0),
    dict(llm_timeout_seconds=10**12),
    dict(llm_timeout_seconds=10**10000),
    dict(recall_timeout_cap=31.0),
    dict(recall_timeout_floor=10**12),
    dict(recall_timeout_cap=10**10000),
], ids=["llm-601", "llm-1e12", "llm-huge-int",
        "cap-31", "floor-1e12", "cap-huge-int"])
def test_huge_finite_timeouts_refused_at_construction(kw):
    with pytest.raises(ValueError):
        RoutePlan(**{**_BASE, **kw})


def test_boundary_timeouts_still_accepted():
    plan = RoutePlan(**_BASE, llm_timeout_seconds=600.0,
                     recall_timeout_cap=30.0, recall_timeout_floor=30.0)
    assert plan.recall_timeout(30.0) == 30.0
    assert route_plan(Route.FAST).recall_timeout(10.0) == 1.0
    assert route_plan(Route.DEEP_FIRST).recall_timeout(0.5) == 5.0
    assert route_plan(Route.FAST_WITH_BACKGROUND_CHECK) \
        .recall_timeout(2.5) == 2.5


@pytest.mark.parametrize("field,value", [
    ("recall_timeout_floor", math.inf),
    ("recall_timeout_floor", math.nan),
    ("recall_timeout_cap", -5.0),
    ("recall_timeout_cap", "999"),
    ("recall_timeout_floor", 10**12),
    ("llm_timeout_seconds", math.inf),
    ("llm_timeout_seconds", 10**12),
    ("context_tokens", -5),
    ("force_recall", "yes"),
    ("reasoning_effort", "turbo"),
])
def test_mutated_honest_plan_refused_at_use(field, value):
    plan = route_plan(Route.FAST)
    object.__setattr__(plan, field, value)
    with pytest.raises(ValueError):
        plan.recall_timeout(2.0)


def test_bare_and_subclass_plans_refused_at_use():
    bare = object.__new__(RoutePlan)
    with pytest.raises(ValueError):
        bare.recall_timeout(2.0)

    class EvilPlan(RoutePlan):
        def __post_init__(self):
            pass

    evil = EvilPlan("none", 2000, llm_timeout_seconds=math.inf,
                    recall_timeout_floor=math.inf)
    with pytest.raises(ValueError):
        evil.recall_timeout(2.0)


@pytest.mark.parametrize(
    "bad", [31.0, 10**12, 10**10000, math.inf, math.nan, 0, -1, True, "2"],
    ids=["31", "1e12", "huge-int", "inf", "nan", "0", "-1", "true", "str"])
def test_configured_recall_budget_bounded(bad):
    # The background-check plan carries no cap of its own, so an
    # unbounded configured budget would pass straight through to
    # asyncio.wait_for and hang the reply path.
    plan = route_plan(Route.FAST_WITH_BACKGROUND_CHECK)
    with pytest.raises(ValueError):
        plan.recall_timeout(bad)
