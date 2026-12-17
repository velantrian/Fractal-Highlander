"""Experience writer hardening: batching, bounds, redaction, hash, erasure.

Regressions for 2026-12-15 autonomous pass: up to 251 sequential graph
queries per ingest, secrets persisted via goal/project/repo/tool fields,
silent truncation past child caps, context-hash collisions from ``|``/``=``
joining, stale children surviving a shrinking re-ingest, and erased run_ids
being resurrected by MERGE.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from experience.models import (
    ErrorEvent,
    ExperienceIngestRequest,
    TestRunEvent as ExperienceTestRunEvent,
    ToolCallEvent,
)
from experience.writer import canonical_tool_args, compute_context_hash, ingest_experience


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(
        "experience.writer.get_config",
        lambda: SimpleNamespace(memory=SimpleNamespace(experience_group_id="experience")),
    )


class _Driver:
    def __init__(self, guard_row=None):
        self.calls = []
        self.guard_row = guard_row

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if "FractalErasure" in query and self.guard_row is not None:
            return SimpleNamespace(records=[self.guard_row])
        return SimpleNamespace(records=[])


def _run(req, driver=None):
    driver = driver or _Driver()
    result = asyncio.run(ingest_experience(SimpleNamespace(driver=driver), req))
    return result, driver


def test_max_payload_is_batched_not_one_query_per_child():
    req = ExperienceIngestRequest(
        status="partial",  # payload records errors; not a clean success
        run_id="r-max",
        project="p",
        repo="r",
        affected_files=[f"f{i}" for i in range(500)],
        tool_calls=[ToolCallEvent(tool=f"t{i}", args={"x": i}) for i in range(500)],
        test_runs=[ExperienceTestRunEvent(command=f"c{i}") for i in range(200)],
        errors=[ErrorEvent(error_type=f"e{i}") for i in range(200)],
    )
    result, driver = _run(req)
    # guard + TaskRun + project + repo + 4 UNWIND batches + 3 cleanups
    assert len(driver.calls) <= 11
    assert result["created"] == {"tool_calls": 100, "test_runs": 50, "errors": 50}
    assert result["truncated"] == {
        "affected_files": 450,
        "tool_calls": 400,
        "test_runs": 150,
        "errors": 150,
    }
    run_kwargs = next(kw for q, kw in driver.calls if "MERGE (tr:TaskRun" in q)
    assert len(run_kwargs["affected_files"]) == 50
    assert len(run_kwargs["tool_chain"]) == 100
    assert len(run_kwargs["provenance_json"]) < 100_000


def test_secrets_in_scalar_fields_are_redacted_before_persistence():
    secret = "API_KEY=supersecretvalue123"
    req = ExperienceIngestRequest(
        status="partial",  # records error_type/errors; not a clean success
        run_id="r-secret",
        task_type=secret,
        goal=secret,
        project=secret,
        repo=f"https://example.invalid/{secret}",
        branch=secret,
        commit=secret,
        error_type=secret,
        affected_files=[secret],
        tool_calls=[ToolCallEvent(tool=secret, command="ok")],
        test_runs=[ExperienceTestRunEvent(framework=secret, command="pytest")],
        errors=[ErrorEvent(error_type=secret, message="m", file=secret, line=3)],
    )
    _, driver = _run(req)
    assert "supersecretvalue123" not in repr([kw for _, kw in driver.calls])


def test_blank_and_duplicate_files_and_blank_project_create_no_nodes():
    req = ExperienceIngestRequest(
        run_id="r-blank",
        project="   ",
        repo="  ",
        affected_files=["", "  ", "a.py", "a.py", "b.py"],
    )
    result, driver = _run(req)
    queries = [q for q, _ in driver.calls]
    assert not any("MERGE (p:Project" in q for q in queries)
    assert not any("MERGE (r:Repo" in q for q in queries)
    file_call = next(kw for q, kw in driver.calls if "MERGE (f:File" in q)
    assert file_call["rows"] == [{"path": "a.py"}, {"path": "b.py"}]
    assert result["truncated"]["affected_files"] == 3


def test_context_hash_has_no_separator_collisions():
    a = ExperienceIngestRequest(task_type="t", repo="r", project="p",
                                stack={"a": "1|b=2"})
    b = ExperienceIngestRequest(task_type="t", repo="r", project="p",
                                stack={"a": "1", "b": "2"})
    assert compute_context_hash(a) != compute_context_hash(b)
    c = ExperienceIngestRequest(task_type="t|x", repo="r", project="p")
    d = ExperienceIngestRequest(task_type="x", repo="r", project="p|t")
    assert compute_context_hash(c) != compute_context_hash(d)
    # Normalisation: stack key case / value spacing / numeric type agree.
    e = ExperienceIngestRequest(task_type="t", stack={"Python": " 3.11 "})
    f = ExperienceIngestRequest(task_type="t", stack={"python": "3.11"})
    assert compute_context_hash(e) == compute_context_hash(f)


@pytest.mark.parametrize("guard_row", [
    {"deleted": True, "quarantined": False, "tombstoned": False},
    {"deleted": False, "quarantined": True, "tombstoned": False},
    {"deleted": False, "quarantined": False, "tombstoned": True},
])
def test_erased_run_id_is_refused_before_any_write(guard_row):
    driver = _Driver(guard_row=guard_row)
    with pytest.raises(ValueError, match="erased or quarantined"):
        _run(ExperienceIngestRequest(run_id="r-erased"), driver)
    assert len(driver.calls) == 1  # the guard read only


def test_shrinking_reingest_cleans_stale_children_and_relationships():
    req = ExperienceIngestRequest(run_id="r-shrink",
                                  tool_calls=[ToolCallEvent(tool="shell")])
    _, driver = _run(req)
    cleanup = [(q, kw) for q, kw in driver.calls if "DETACH DELETE child" in q]
    assert len(cleanup) == 1
    keep = cleanup[0][1]["keep"]
    tool_call = next(kw for q, kw in driver.calls if "MERGE (t:ToolCall" in q)
    assert keep == [tool_call["rows"][0]["uuid"]]
    assert any("AFFECTED_FILE" in q and "DELETE r" in q for q, _ in driver.calls)
    assert any("IN_PROJECT|IN_REPO" in q and "DELETE r" in q for q, _ in driver.calls)


def test_oversized_tool_args_become_explicit_truncation_marker():
    encoded, digest = canonical_tool_args({"blob": "y" * 200_000})
    marker = json.loads(encoded)
    assert marker["_truncated"] is True
    assert marker["sha256"] == digest
    assert len(encoded) < 200


@pytest.mark.parametrize("kwargs", [
    {"quality_score": float("nan")},
    {"quality_score": float("inf")},
    {"quality_score": True},
    {"duration_ms": -5},
    {"duration_ms": True},
    {"tool_calls": [{"tool": "t", "exit_code": True}]},
    {"tool_calls": [{"tool": "  "}]},
    {"errors": [{"error_type": "e", "line": -3}]},
    {"started_at": "2026-01-02T00:00:00Z", "ended_at": "2026-01-01T00:00:00Z"},
    {"run_id": "x" * 201},
    {"goal": "g" * 100_001},
])
def test_model_rejects_malformed_experience(kwargs):
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(**kwargs)


def test_naive_timestamps_are_stored_with_utc_offset():
    req = ExperienceIngestRequest(
        run_id="r-naive", started_at="2026-01-01T10:00:00",
        ended_at="2026-01-01T11:00:00",
    )
    _, driver = _run(req)
    run_kwargs = next(kw for q, kw in driver.calls if "MERGE (tr:TaskRun" in q)
    assert run_kwargs["started_at"].endswith("+00:00")
    assert run_kwargs["ended_at"].endswith("+00:00")
