"""Experience writer boundary hardening (2026-12-15 autonomous cycle).

The pydantic models enforce the contract on the normal path, but the
writer is the last boundary before durable graph writes: a
model_construct/hostile caller bypassed it and stored provenance
version/state, status and run_id verbatim (secrets, NUL/ESC, newline
forgery), walked int/float subclasses with lying comparisons past the
numeric bounds, hung the envelope builder on an endless tags iterable,
collided context hashes on norm-equal stack keys, crashed on lone
surrogates, overwrote stack entries on truncated-key collisions,
forged stack_kv lines, and falsified truncated accounting with a
lying list __len__.
"""
import asyncio
from types import SimpleNamespace

import pytest

from experience.models import (
    ExperienceIngestRequest,
    ExperienceProvenance,
    ToolCallEvent,
    ToolCallProvenance,
)
from experience.writer import (
    build_experience_provenance_envelope,
    canonical_tool_args,
    compute_context_hash,
    ingest_experience,
)


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(
        "experience.writer.get_config",
        lambda: SimpleNamespace(memory=SimpleNamespace(experience_group_id="experience")),
    )


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return SimpleNamespace(records=[])


def _req(**kw):
    base = dict(
        goal="g", tool_calls=[], test_runs=[], errors=[], affected_files=[],
        stack={}, quality_score=None, duration_ms=None, started_at=None,
        ended_at=None, task_type="t", project=None, repo=None, branch=None,
        commit=None, error_type=None, provenance=None, status="success",
        run_id="r-1",
    )
    base.update(kw)
    return ExperienceIngestRequest.model_construct(**base)


def _run(req):
    driver = _Driver()
    result = asyncio.run(ingest_experience(SimpleNamespace(driver=driver), req))
    return result, driver


def test_provenance_version_and_state_are_rechecked():
    prov = ExperienceProvenance.model_construct(
        version="API_KEY=hunter2secret\nforged", provenance_state="complete\x00\x1b[2K",
        provider="p", model=None, runtime_id=None, os_name=None,
        environment_id=None, capability_profile_hash=None, trace_id=None,
        parent_span_id=None,
    )
    with pytest.raises(ValueError):
        build_experience_provenance_envelope(_req(provenance=prov))
    tool_prov = ToolCallProvenance.model_construct(
        version="tool-provenance-v0", provenance_state="x\ny",
        canonical_tool_id=None, tool_version=None, tool_schema_digest=None,
        capabilities=[], permission_scope=[], trace_id=None, parent_span_id=None,
    )
    call = ToolCallEvent.model_construct(
        tool="t", args=None, exit_code=0, duration_ms=0, command=None,
        stdout=None, stderr=None, provenance=tool_prov,
    )
    with pytest.raises(ValueError):
        build_experience_provenance_envelope(_req(tool_calls=[call]))


def test_status_and_run_id_are_rechecked():
    with pytest.raises(ValueError):
        _run(_req(status="success\nforged=1"))
    for bad_run_id in ("id\nforged", "id\x00x", "id\x1b[31m", "x" * 201,
                       "API_KEY=hunter2secret"):
        with pytest.raises(ValueError):
            _run(_req(run_id=bad_run_id))


def test_numeric_subclasses_cannot_walk_past_bounds():
    class EvilInt(int):
        def __lt__(self, other):
            return False

    class EvilFloat(float):
        def __lt__(self, other):
            return False

        def __gt__(self, other):
            return False

    with pytest.raises(ValueError):
        _run(_req(duration_ms=EvilInt(-5)))
    with pytest.raises(ValueError):
        _run(_req(quality_score=EvilFloat(99.0)))
    call = ToolCallEvent.model_construct(
        tool="t", args=None, exit_code=EvilInt(0), duration_ms=0,
        command=None, stdout=None, stderr=None, provenance=None,
    )
    with pytest.raises(ValueError):
        _run(_req(tool_calls=[call]))


def test_tags_iterable_is_bounded_and_typed():
    def endless():
        while True:
            yield "x"

    tool_prov = ToolCallProvenance.model_construct(
        version="tool-provenance-v0", provenance_state="unknown",
        canonical_tool_id=None, tool_version=None, tool_schema_digest=None,
        capabilities=endless(), permission_scope=[], trace_id=None,
        parent_span_id=None,
    )
    call = ToolCallEvent.model_construct(
        tool="t", args=None, exit_code=0, duration_ms=0, command=None,
        stdout=None, stderr=None, provenance=tool_prov,
    )
    with pytest.raises(TypeError):
        build_experience_provenance_envelope(_req(tool_calls=[call]))


def test_context_hash_keeps_norm_colliding_stack_keys():
    both = compute_context_hash(_req(stack={"A": "1", "a": "2"}))
    single = compute_context_hash(_req(stack={"a": "2"}))
    reordered = compute_context_hash(_req(stack={"a": "2", "A": "1"}))
    assert both != single
    assert both == reordered


def test_lone_surrogates_fail_closed_cleanly():
    with pytest.raises(ValueError):
        canonical_tool_args({"x": "\ud800secret"})
    with pytest.raises(ValueError):
        _run(_req(stack={"k": "\ud800"}))


def test_stack_kv_cannot_forge_entries_and_keys_do_not_overwrite():
    result, driver = _run(_req(stack={"k\nforged=1": "v", "a=b": "c"}))
    main = [kw for q, kw in driver.calls if "MERGE (tr:TaskRun" in q][0]
    assert all("\n" not in entry and "\x00" not in entry for entry in main["stack_kv"])
    assert all(entry.count("=") == 1 for entry in main["stack_kv"])

    k1, k2 = "x" * 256 + "A", "x" * 256 + "B"
    _, driver2 = _run(_req(stack={k1: "1", k2: "2"}))
    main2 = [kw for q, kw in driver2.calls if "MERGE (tr:TaskRun" in q][0]
    # First entry wins; the colliding second is omitted, not overwritten.
    assert '"1"' in main2["stack_json"] and '"2"' not in main2["stack_json"]
    assert len(main2["stack_kv"]) == 1


def test_lying_list_len_cannot_falsify_truncated_accounting():
    class LyingList(list):
        def __len__(self):
            return 0

    call = ToolCallEvent.model_construct(
        tool="t", args=None, exit_code=0, duration_ms=0, command=None,
        stdout=None, stderr=None, provenance=None,
    )
    result, _ = _run(_req(tool_calls=LyingList([call] * 103)))
    assert result["created"]["tool_calls"] == 100
    assert result["truncated"]["tool_calls"] == 3


def test_oversized_raw_text_is_refused_before_redaction():
    with pytest.raises(ValueError):
        _run(_req(goal="x" * 300_000))


def test_fullwidth_credential_keys_do_not_bypass_redaction():
    from experience.redaction import redact_text, redact_value

    assert redact_value({"ａｐｉ＿ｋｅｙ": "hunter2secret"}) == {
        "ａｐｉ＿ｋｅｙ": "[REDACTED]"
    }
    assert "hunter2secret" not in redact_text("ａｐｉ＿ｋｅｙ=hunter2secret")
    encoded, _ = canonical_tool_args({"ｐａｓｓｗｏｒｄ": "hunter2secret"})
    assert "hunter2secret" not in encoded
