"""FA-FE hardening: eval labels, benchmark report, viz export, retrieval rows."""
import asyncio

import pytest

from benchmarks.benchmark import print_report, summarize_times
from core.graphrag_policy import RetrievalMode
from eval.agent_memory_adversarial import EnvironmentProfile
from eval.retrieval_eval import EvalCase
from experience.retrieval import _filter_text, _normalized_names, assess_pattern_applicability
from knowledge.retrieval import search_knowledge
from visualization.visualization_export import _node_from_record

BIDI = "x\u202e"
ZWSP = "imp\u200borts"
SURR = "a\ud800"


def test_eval_labels_reject_format_lookalikes():
    with pytest.raises(ValueError):
        EvalCase(BIDI, "q", RetrievalMode.LOCAL, ("episodes",))
    with pytest.raises(ValueError):
        EvalCase("ok", "q" + BIDI, RetrievalMode.LOCAL, ("episodes",))
    with pytest.raises(ValueError):
        EnvironmentProfile(environment_id=BIDI)
    with pytest.raises(ValueError):
        EnvironmentProfile(environment_id="ok", available_tools=frozenset({SURR}))


def test_benchmark_report_rejects_forged_stats(capsys):
    with pytest.raises((ValueError, TypeError)):
        summarize_times("123")
    base = {"count": 1, "avg_ms": 1.0, "errors": 0}
    for forged in (
        {"count": "x", "avg_ms": 1.0},
        {"count": 1, "avg_ms": "fast"},
        {"count": 1, "avg_ms": float("nan")},
        {"count": 1, "avg_ms": 1.0, "errors": "many"},
        {"count": 1, "avg_ms": 1.0, "errors": 1, "error_types": "boom"},
    ):
        with pytest.raises(ValueError):
            asyncio.run(print_report({"group_id": "g", "add_episode": forged, "search": base}))
    asyncio.run(print_report({"group_id": "g\nFAKE ✓", "add_episode": base, "search": base}))
    assert "FAKE" not in capsys.readouterr().out


def test_viz_node_caps_and_cleans():
    uuid, node = _node_from_record(
        {"uuid": "u1", "labels": ["Entity"], "name": "x" * 100000,
         "summary": "y" * 100000, "group_id": "g\nFAKE\u202e"}
    )
    assert len(node["label"]) <= 200 and len(node["title"]) <= 500
    assert "\n" not in node["group"] and "\u202e" not in node["group"]
    assert _node_from_record({"uuid": BIDI, "labels": ["Entity"]}) is None
    assert _node_from_record({"uuid": "u" * 300, "labels": ["Entity"]}) is None


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records
        self.kw = None

    async def execute_query(self, query, **kw):
        self.kw = kw
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


def test_knowledge_search_survives_malformed_rows():
    records = [
        {"kind": "Entity", "uuid": BIDI, "summary": "bad id", "score": 1.0},
        "not-a-dict",
        {"kind": "Entity", "uuid": "u2", "summary": "ok\u202e text", "score": True},
    ]
    out = asyncio.run(search_knowledge(_Graphiti(records), "hello"))
    assert [o["uuid"] for o in out] == ["u2"]
    assert "\u202e" not in out[0]["text"] and out[0]["score"] is None
    assert asyncio.run(search_knowledge(_Graphiti(None), "hello")) == []
    assert asyncio.run(search_knowledge(_Graphiti("abc"), "hello")) == []
    with pytest.raises(ValueError):
        asyncio.run(search_knowledge(_Graphiti([]), "hello", group_id=ZWSP))


def test_experience_names_bounded_and_clean():
    with pytest.raises((TypeError, ValueError)):
        _normalized_names([f"t{i}" for i in range(5000)])
    with pytest.raises(TypeError):
        _normalized_names([SURR])
    with pytest.raises(ValueError):
        _filter_text(BIDI, "task_type")
    # Dirty recorded tool name => provenance unknown => constrained reuse fails closed.
    verdict = assess_pattern_applicability({"tools": ["git\u202e"]}, available_tools=["git"])
    assert verdict["applicable"] is False and verdict["tool_requirement_known"] is False
