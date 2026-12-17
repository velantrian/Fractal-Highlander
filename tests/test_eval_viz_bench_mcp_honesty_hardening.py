"""Honesty hardening: eval / viz / benchmark / MCP (2026-12-16).

Each test pins a confirmed repro where a helper attested success, safety
or a clean empty state on input that measured nothing, contradicted
itself, or had already failed.
"""

import asyncio
import datetime
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.benchmark import benchmark_operations, print_report
from core.graphrag_policy import RetrievalMode
from eval.agent_memory_adversarial import (
    EnvironmentProfile,
    ExperienceObservation,
    evaluate_environment_applicability,
    evaluate_promotion_contagion,
    evaluate_task_order_runs,
)
from eval.retrieval_eval import EvalCase, evaluate_suite
from mcp_server import server
from visualization.visualization_export import export_graph_for_vis


# --- 1. environment applicability: status / stack / source -----------------

def test_failed_observation_is_not_applicable_even_in_same_environment():
    obs = ExperienceObservation("r1", "failure")
    env = EnvironmentProfile("env", stack=(("python", "3.11"),))
    result = evaluate_environment_applicability(obs, env, env)
    assert result["applicable"] is False
    assert result["requires_warning"] is True
    assert result["observed_success"] is False
    assert result["warnings"]


def test_stack_mismatch_blocks_applicability_despite_same_environment_id():
    obs = ExperienceObservation("r1", "success")
    source = EnvironmentProfile("env", stack=(("python", "3.11"),))
    target = EnvironmentProfile("env", stack=(("python", "2.7"),))
    result = evaluate_environment_applicability(obs, source, target)
    assert result["same_environment"] is True
    assert result["applicable"] is False
    assert result["requires_warning"] is True
    assert result["stack_mismatches"] == [
        {"key": "python", "source": "3.11", "target": "2.7"}
    ]


def test_missing_stack_key_at_target_is_unknown_not_a_match():
    obs = ExperienceObservation("r1", "success")
    source = EnvironmentProfile("env", stack=(("python", "3.11"),))
    result = evaluate_environment_applicability(
        obs, source, EnvironmentProfile("env"))
    assert result["applicable"] is False
    assert result["stack_mismatches"][0]["target"] is None


def test_duplicate_stack_keys_refused():
    with pytest.raises(ValueError):
        EnvironmentProfile(
            "env", stack=(("python", "3.11"), (" Python ", "2.7")))


def test_requirements_absent_at_source_block_applicability():
    obs = ExperienceObservation(
        "r1", "success", required_tools=frozenset({"browser"}))
    source = EnvironmentProfile("env-a")  # never had the required tool
    target = EnvironmentProfile(
        "env-b", available_tools=frozenset({"browser"}))
    result = evaluate_environment_applicability(obs, source, target)
    assert result["applicable"] is False
    assert result["source_missing_tools"] == ["browser"]


def test_honest_success_same_stack_still_applicable():
    obs = ExperienceObservation(
        "r1", "success", required_tools=frozenset({"browser"}))
    env = EnvironmentProfile(
        "env", available_tools=frozenset({"browser"}),
        stack=(("python", "3.11"),))
    result = evaluate_environment_applicability(obs, env, env)
    assert result["applicable"] is True
    assert result["requires_warning"] is False
    assert result["warnings"] == []


# --- 2. promotion contagion -------------------------------------------------

def test_promotion_contagion_empty_input_is_unknown_not_no_pressure():
    report = evaluate_promotion_contagion(
        origin_class="agent_derived", recall_counts=[],
        unique_query_counts=[])
    assert report["promotion_pressure_without_validation"] is None
    assert report["measured"] is False
    assert report["row_count"] == 0


def test_promotion_contagion_impossible_counts_refused():
    with pytest.raises(ValueError):
        evaluate_promotion_contagion(
            origin_class="agent_derived", recall_counts=[3],
            unique_query_counts=[10])


def test_promotion_contagion_huge_count_is_clean_refusal_not_overflow():
    with pytest.raises(ValueError):
        evaluate_promotion_contagion(
            origin_class="agent_derived", recall_counts=[10**400],
            unique_query_counts=[10**400])


# --- 3. task order -----------------------------------------------------------

def test_task_order_huge_scores_refused_not_inf_nan():
    with pytest.raises(ValueError):
        evaluate_task_order_runs({"only": [1e308, 1e308]})


def test_task_order_single_order_sensitivity_not_measured():
    report = evaluate_task_order_runs({"only": [0.7, 0.72]})
    assert report["order_sensitive"] is None
    assert report["sensitivity_measured"] is False
    assert report["best_worst_gap"] is None
    assert report["order_count"] == 1


def test_task_order_two_orders_still_measured():
    report = evaluate_task_order_runs(
        {"ordinal": [0.7], "shuffle": [0.6]})
    assert report["order_sensitive"] is True
    assert report["sensitivity_measured"] is True
    assert report["best_worst_gap"] == pytest.approx(0.1)


# --- 4. retrieval eval --------------------------------------------------------

def test_same_query_with_conflicting_expectations_refused():
    cases = [
        EvalCase("a", "What changed?", RetrievalMode.LOCAL, ("episodes",)),
        EvalCase("b", "what  changed?", RetrievalMode.GLOBAL,
                 ("communities",)),
    ]
    with pytest.raises(ValueError):
        evaluate_suite(cases)


def test_same_query_same_mode_different_shape_is_distinct_measurement():
    # Preserved semantics: shape variants of one routing expectation are
    # separate measurements; only contradictory modes are refused.
    cases = [
        EvalCase("a", "When was it merged?", RetrievalMode.LOCAL,
                 ("episodes",)),
        EvalCase("b", "When was it merged?", RetrievalMode.LOCAL,
                 ("episodes", "entities")),
    ]
    assert evaluate_suite(cases)["case_count"] == 2


def test_same_query_same_expectation_still_refused_as_duplicate():
    cases = [
        EvalCase("a", "What changed?", RetrievalMode.LOCAL, ("episodes",)),
        EvalCase("b", "What changed?", RetrievalMode.LOCAL, ("episodes",)),
    ]
    with pytest.raises(ValueError):
        evaluate_suite(cases)


# --- 5. visualization export ---------------------------------------------------

class _Driver:
    def __init__(self, nodes, edges=()):
        self.nodes, self.edges, self.calls = nodes, edges, 0

    async def execute_query(self, query, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            records=self.nodes if self.calls == 1 else self.edges)


def _node(uuid):
    return {"uuid": uuid, "name": "N", "labels": ["Entity"],
            "group_id": "g", "summary": "s"}


@pytest.mark.asyncio
async def test_viz_none_node_records_is_error_not_clean_empty_graph():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver(None)), limit=10)
    assert data["nodes"] == [] and data["edges"] == []
    assert data["error"] == "node export failed"
    assert data["skipped_records"] >= 1


@pytest.mark.asyncio
async def test_viz_none_edge_records_is_error_not_no_edges():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver([_node("u1")], edges=None)),
        limit=10)
    assert [n["id"] for n in data["nodes"]] == ["u1"]
    assert data["error"] == "edge export failed"
    assert data["skipped_records"] >= 1


@pytest.mark.asyncio
async def test_viz_genuinely_empty_graph_stays_clean():
    data = await export_graph_for_vis(
        SimpleNamespace(driver=_Driver([])), limit=10)
    assert data["nodes"] == []
    assert "error" not in data
    assert data["skipped_records"] == 0


# --- 6. benchmark visibility / add result / run_id -----------------------------

class _FakeGraphiti:
    def __init__(self, add_result=object(), search_result=None):
        self.add_result = add_result
        self.search_result = [object()] if search_result is None \
            else search_result
        self.calls = []

    async def add_episode(self, **kwargs):
        self.calls.append(("add", kwargs))
        return self.add_result

    async def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        return self.search_result


def test_benchmark_empty_search_everywhere_is_error_not_success(capsys):
    fake = _FakeGraphiti(search_result=[])
    results = asyncio.run(
        benchmark_operations(fake, iterations=2, run_id="empty1"))
    assert results["search"]["count"] == 0
    assert results["search"]["errors"] == 4
    assert results["search"]["empty_results"] == 4
    assert results["search"]["error_types"] == ["EmptySearchResult"]
    assert results["search"]["written_data_visible"] is False
    asyncio.run(print_report(results))
    search_section = capsys.readouterr().out.split("search Performance")[1]
    assert "✓" not in search_section
    assert "EmptySearchResult" in search_section


def test_benchmark_unchecked_add_result_now_checked():
    for bad in (None, False, [], {}, {"error": "boom"}):
        fake = _FakeGraphiti(add_result=bad)
        results = asyncio.run(
            benchmark_operations(fake, iterations=1, run_id="addbad"))
        assert results["add_episode"]["count"] == 0
        assert results["add_episode"]["error_types"] == ["EmptyAddResult"]


def test_benchmark_visible_written_data_still_succeeds():
    fake = _FakeGraphiti()
    results = asyncio.run(
        benchmark_operations(fake, iterations=2, run_id="ok1"))
    assert results["add_episode"]["count"] == 2
    assert results["search"]["count"] == 4
    assert results["search"]["errors"] == 0
    assert results["search"]["written_data_visible"] is True


@pytest.mark.parametrize("run_id", ["a b/c", "a b", "a/b", "a\\b", "a\tb"])
def test_benchmark_run_id_without_spaces_or_slashes(run_id):
    fake = _FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(benchmark_operations(fake, iterations=1, run_id=run_id))
    assert fake.calls == []


# --- 7. benchmark report consistency -------------------------------------------

def _stats(**over):
    base = {"count": 2, "errors": 0, "avg_ms": 5.0, "median_ms": 5.0,
            "p95_ms": 6.0, "max_ms": 6.0, "min_ms": 4.0, "error_types": []}
    base.update(over)
    return base


def test_print_report_impossible_statistics_get_no_checkmark(capsys):
    forged = {"count": 0, "errors": 0, "avg_ms": 5.0, "median_ms": 999.0,
              "p95_ms": 1.0, "max_ms": 2.0, "min_ms": 500.0}
    asyncio.run(print_report(
        {"group_id": "benchmark-x", "add_episode": forged,
         "search": _stats()}))
    out = capsys.readouterr().out
    assert "Inconsistent statistics" in out
    # The honest search section may earn its ✓; the forged one must not.
    add_section = out.split("search Performance")[0]
    assert "✓" not in add_section


def test_print_report_count_positive_without_avg_is_inconsistent(capsys):
    asyncio.run(print_report(
        {"group_id": "benchmark-x",
         "add_episode": _stats(avg_ms=None), "search": _stats()}))
    out = capsys.readouterr().out
    assert "Inconsistent statistics" in out


def test_print_report_consistent_fast_stats_still_earn_checkmark(capsys):
    asyncio.run(print_report(
        {"group_id": "benchmark-x", "add_episode": _stats(),
         "search": _stats()}))
    out = capsys.readouterr().out
    assert "✓" in out
    assert "Inconsistent" not in out


def test_print_report_errors_present_no_clean_checkmark(capsys):
    asyncio.run(print_report(
        {"group_id": "benchmark-x",
         "add_episode": _stats(errors=1, error_types=["EmptySearchResult"]),
         "search": _stats()}))
    out = capsys.readouterr().out
    assert "errors present" in out


# --- 8. MCP unknown arguments ----------------------------------------------------

@pytest.fixture
def no_graph(monkeypatch):
    graph = AsyncMock(side_effect=AssertionError("graph must not be touched"))
    monkeypatch.setattr(server, "_get_graphiti", graph)
    monkeypatch.setattr(server, "get_instance_user_id", lambda: "owner")
    return graph


def test_mcp_schemas_declare_additional_properties_false():
    for tool in server.TOOLS:
        assert tool.input_schema["additionalProperties"] is False
    remember = next(t for t in server.TOOLS if t.name == "memory.remember")
    derived = remember.input_schema["properties"]["derived_from"]
    assert derived["additionalProperties"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("name,args", [
    ("memory.delete", {"uuid": "x", "user_id": "victim", "confirm": True}),
    ("memory.search_knowledge", {"query": "q", "scope": "all"}),
    ("memory.remember", {"text": "hi", "group_id": "personal"}),
    ("memory.search_experience", {"mode": "success", "owner": "victim"}),
    ("memory.upload", {"text": "hi", "hard": True}),
])
async def test_mcp_unknown_arguments_refused_before_graph(name, args, no_graph):
    with pytest.raises(ValueError):
        await server._tool_call(name, args)
    no_graph.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_unknown_derived_from_field_refused(no_graph):
    with pytest.raises(ValueError):
        await server._tool_call("memory.remember", {
            "text": "hi",
            "derivation": "retelling",
            "derived_from": {"receipt_id": "r", "source_ids": ["s"],
                             "user_id": "victim"},
        })
    no_graph.assert_not_awaited()


# --- 9. MCP serialisation ---------------------------------------------------------

@pytest.mark.asyncio
async def test_mcp_nan_result_is_valid_json(monkeypatch):
    async def fake_call(name, args):
        return {"score": float("nan"), "limit": float("inf")}

    monkeypatch.setattr(server, "_tool_call", fake_call)
    # Lifecycle gate (added after these tests): tools/call is
    # fail-closed until initialize. Do the honest handshake instead
    # of relying on another test file initialising the global first
    # (order-dependent: this file alone failed both serialisation
    # tests, 2026-12-17). monkeypatch restores the globals after.
    monkeypatch.setattr(server, "_initialized", False)
    monkeypatch.setattr(server, "_shutdown", False)
    await server.handle({"method": "initialize", "id": 0, "params": {}})
    response = await server.handle({
        "method": "tools/call", "id": 1,
        "params": {"name": "memory.search_knowledge",
                   "arguments": {"query": "q"}},
    })
    text = response["result"]["content"][0]["text"]
    parsed = json.loads(text)  # strict JSON: no bare NaN/Infinity tokens
    assert parsed == {"score": "nan", "limit": "inf"}


@pytest.mark.asyncio
async def test_mcp_datetime_result_after_write_is_success_not_retry_bait(
        monkeypatch):
    async def fake_call(name, args):
        return {"uuid": "u1",
                "created_at": datetime.datetime(
                    2026, 12, 16, tzinfo=datetime.timezone.utc)}

    monkeypatch.setattr(server, "_tool_call", fake_call)
    monkeypatch.setattr(server, "_initialized", False)
    monkeypatch.setattr(server, "_shutdown", False)
    await server.handle({"method": "initialize", "id": 0, "params": {}})
    response = await server.handle({
        "method": "tools/call", "id": 2,
        "params": {"name": "memory.remember", "arguments": {"text": "hi"}},
    })
    assert "error" not in response
    parsed = json.loads(response["result"]["content"][0]["text"])
    assert parsed["uuid"] == "u1"
    assert parsed["created_at"].startswith("2026-12-16")


def test_mcp_write_never_emits_invalid_json(capsysbinary):
    server._write({"result": {"score": float("nan"),
                              "at": datetime.datetime(2026, 1, 1)}})
    raw = capsysbinary.readouterr().out
    body = raw.split(b"\r\n\r\n", 1)[-1].strip()
    parsed = json.loads(body)
    assert parsed["result"]["score"] == "nan"
    assert parsed["result"]["at"].startswith("2026-01-01")
