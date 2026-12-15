"""Experience retrieval: one-shot constraints, tool identity, row bounds.

A generator of forbidden tools used to be consumed by the first pattern,
so later patterns passed unchecked; a homoglyph tool name evaded exact
forbidden matching; forged applicability receipts rode through
unconstrained; malformed driver rows could hang or blow up the caller.
"""
import asyncio
import itertools
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from experience.retrieval import (
    _rows,
    assess_pattern_applicability,
    filter_success_patterns_for_environment,
    get_antipatterns,
    get_success_patterns,
)
from mcp_server import server

ROWS = [
    {"run_id": "1", "tools": ["browser"]},
    {"run_id": "2", "tools": ["shell"]},
]


def test_forbidden_generator_applies_to_every_row():
    result = filter_success_patterns_for_environment(
        ROWS, forbidden_tools=iter(["shell"])
    )
    assert [row["run_id"] for row in result] == ["1"]


def test_available_generator_applies_to_every_row():
    result = filter_success_patterns_for_environment(
        ROWS, available_tools=iter(["browser", "shell"])
    )
    assert [row["run_id"] for row in result] == ["1", "2"]


def test_garbage_constraint_fails_before_consuming_patterns():
    consumed = []

    def patterns():
        consumed.append(True)
        yield {"run_id": "1", "tools": ["browser"]}

    with pytest.raises(TypeError):
        filter_success_patterns_for_environment(
            patterns(), forbidden_tools=iter(["ok", 7])
        )
    assert consumed == []


def test_homoglyph_recorded_tool_is_unknown_not_applicable():
    verdict = assess_pattern_applicability(
        {"tools": ["g\u0456t"]}, forbidden_tools=["git"]
    )
    assert verdict["applicable"] is False
    assert verdict["tool_requirement_known"] is False


def test_spaced_recorded_tool_is_unknown_and_constraint_refused():
    verdict = assess_pattern_applicability(
        {"tools": ["git hub"]}, forbidden_tools=["git"]
    )
    assert verdict["applicable"] is False
    with pytest.raises(TypeError):
        assess_pattern_applicability({"tools": ["git"]}, forbidden_tools=["g\u0456t"])
    with pytest.raises(TypeError):
        assess_pattern_applicability({"tools": ["git"]}, available_tools=["git hub"])


def test_casefold_tool_identity_both_sides():
    verdict = assess_pattern_applicability(
        {"tools": ["STRASSE"]}, available_tools=["straße"]
    )
    assert verdict["applicable"] is True
    assert verdict["required_tools"] == ["strasse"]


def test_forged_applicability_never_rides_through():
    forged = {"run_id": "x", "tools": ["shell"],
              "applicability": {"applicable": True}}
    (row,) = filter_success_patterns_for_environment([forged])
    assert "applicability" not in row
    assert filter_success_patterns_for_environment(
        [forged], forbidden_tools=["shell"]
    ) == []


def test_rows_malformed_stream_is_bounded():
    result = NS(records=itertools.repeat(123))
    assert _rows(result) == []


def test_rows_overbound_fields_dropped_not_truncated():
    huge_goal = {"run_id": "1", "goal": "x" * 100_001}
    huge_tools = {"run_id": "2", "tools": ["a"] * 1_001}
    ok = {"run_id": "3", "goal": "fine", "tools": ["browser"]}
    assert _rows(NS(records=[huge_goal, huge_tools, ok])) == [ok]


def _graphiti(records):
    calls = []

    async def execute_query(_query, **kwargs):
        calls.append(kwargs)
        offset = kwargs.get("offset", 0)
        return NS(records=records[offset:offset + kwargs["limit"]])

    return NS(driver=NS(execute_query=execute_query)), calls


def test_success_patterns_drop_unidentifiable_and_homoglyph_ids(monkeypatch):
    monkeypatch.setattr(
        "experience.retrieval._experience_group_id", lambda: "experience"
    )
    records = [
        {"tools": ["browser"]},
        {"run_id": "run-\u0430", "tools": ["browser"]},  # Cyrillic а twin
        {"run_id": "run-1", "tools": ["browser"]},
    ]
    graphiti, _calls = _graphiti(records)
    rows = asyncio.run(get_success_patterns(
        graphiti, task_type=None, context_hash=None, limit=5
    ))
    assert [row["run_id"] for row in rows] == ["run-1"]


def test_constrained_generator_survives_pagination(monkeypatch):
    monkeypatch.setattr(
        "experience.retrieval._experience_group_id", lambda: "experience"
    )
    records = [
        {"run_id": f"bad-{i}", "tools": ["shell"]} for i in range(51)
    ] + [{"run_id": "good", "tools": ["browser"]}]
    graphiti, calls = _graphiti(records)
    rows = asyncio.run(get_success_patterns(
        graphiti, task_type=None, context_hash=None, limit=1,
        forbidden_tools=iter(["shell"]),
    ))
    assert [row["run_id"] for row in rows] == ["good"]
    assert len(calls) == 2


def test_garbage_inputs_fail_before_graph(monkeypatch):
    monkeypatch.setattr(
        "experience.retrieval._experience_group_id", lambda: "experience"
    )
    graphiti, calls = _graphiti([])
    with pytest.raises(TypeError):
        asyncio.run(get_success_patterns(
            graphiti, task_type=None, context_hash=None,
            forbidden_tools=iter(["ok", 7]),
        ))
    with pytest.raises(ValueError):
        asyncio.run(get_antipatterns(
            graphiti, task_type="x" * 501, context_hash=None
        ))
    assert calls == []


@pytest.mark.asyncio
async def test_mcp_antipatterns_refuse_silently_dropped_constraints(monkeypatch):
    graph = AsyncMock(side_effect=AssertionError("graph must not be touched"))
    monkeypatch.setattr(server, "_get_graphiti", graph)
    monkeypatch.setattr(server, "get_instance_user_id", lambda: "owner")
    with pytest.raises(ValueError):
        await server._tool_call(
            "memory.search_experience",
            {"mode": "antipatterns", "forbidden_tools": ["shell"]},
        )
    graph.assert_not_awaited()
