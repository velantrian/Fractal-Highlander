"""Raw-count pagination: corrupt rows must not hide later valid patterns.

Regression for the Gemini Hydrogen sandbox finding (2026-12-15), applied
to the original plus the unconstrained shortfall and stuck-driver cases:
offset/stop decisions used the cleaned page length, so one NaN row in a
full page ended pagination and every later applicable pattern vanished.
"""

import asyncio
from types import SimpleNamespace as NS

from experience.retrieval import get_success_patterns


def _graphiti(records, calls, *, stuck=False):
    async def execute_query(_query, **params):
        offset, limit = params["offset"], params["limit"]
        calls.append((offset, limit))
        start = 0 if stuck else offset
        return NS(records=records[start : start + limit])

    return NS(driver=NS(execute_query=execute_query))


def _run(graphiti, **kwargs):
    return asyncio.run(
        get_success_patterns(
            graphiti, task_type=None, context_hash=None, **kwargs
        )
    )


def test_constrained_pagination_survives_malformed_row_in_full_page():
    records = (
        [{"run_id": f"bad-{i}", "tools": ["shell"]} for i in range(49)]
        + [{"run_id": "corrupt-49", "tools": ["git"],
            "quality_score": float("nan")}]
        + [{"run_id": "good-50", "tools": ["git"]},
           {"run_id": "good-51", "tools": ["git"]}]
    )
    calls = []
    rows = _run(_graphiti(records, calls), limit=5, available_tools=["git"])
    assert calls == [(0, 50), (50, 50)]
    assert [r["run_id"] for r in rows] == ["good-50", "good-51"]


def test_constrained_pagination_survives_all_malformed_full_page():
    records = (
        [{"run_id": f"corrupt-{i}", "tools": ["git"],
          "quality_score": float("nan")} for i in range(50)]
        + [{"run_id": "good-50", "tools": ["git"]}]
    )
    calls = []
    rows = _run(_graphiti(records, calls), limit=5, available_tools=["git"])
    assert calls == [(0, 50), (50, 50)]
    assert [r["run_id"] for r in rows] == ["good-50"]


def test_constrained_pagination_stops_on_stuck_malformed_page():
    records = [
        {"run_id": f"corrupt-{i}", "tools": ["git"],
         "quality_score": float("nan")}
        for i in range(50)
    ]
    calls = []
    rows = _run(
        _graphiti(records, calls, stuck=True), limit=5,
        available_tools=["git"],
    )
    assert rows == []
    assert len(calls) == 2  # repeat detected, not _MAX_PAGES round-trips


def test_unconstrained_shortfall_paginates_until_limit_filled():
    records = (
        [{"run_id": "corrupt", "tools": ["git"],
          "quality_score": float("nan")}]
        + [{"run_id": f"g{i}", "tools": ["git"]} for i in range(5)]
    )
    calls = []
    rows = _run(_graphiti(records, calls), limit=3)
    assert [r["run_id"] for r in rows] == ["g0", "g1", "g2"]
    assert calls == [(0, 3), (3, 3)]


def test_unconstrained_full_page_stays_single_fast_call():
    records = [{"run_id": f"g{i}", "tools": ["git"]} for i in range(10)]
    calls = []
    rows = _run(_graphiti(records, calls), limit=3)
    assert [r["run_id"] for r in rows] == ["g0", "g1", "g2"]
    assert calls == [(0, 3)]


def test_unconstrained_stops_on_stuck_duplicate_page():
    records = [{"run_id": "same", "tools": ["git"]}] * 3
    calls = []
    rows = _run(_graphiti(records, calls, stuck=True), limit=3)
    assert [r["run_id"] for r in rows] == ["same"]
    assert len(calls) == 2
