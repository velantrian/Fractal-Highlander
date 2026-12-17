"""Writer/embeddings/rate-limit attestation hardening (2026-12-16).

Open probe items from the previous cycle, reproduced before fixing:

* writer: model_construct bypassed the model validators and the writer
  attested "complete" provenance recording nothing, a passed test run
  with no command, mixed-script tool/branch twins, capabilities/stack
  past their caps silently truncated (context hash depended on the
  insertion order of the dropped tail), a cancellation-swallowing
  driver attested ok past the driver timeout, and datetime
  subclass/foreign-tzinfo stamps were stored as-is.
* embeddings: cache load scanned/validated the whole file under the
  lock (200k rows at max_size=10) and logged a loaded count larger
  than the cache could hold; the provider call had no timeout.
* rate_limit_retry: a synchronous on_rate_limit callback hung the
  retry outside every budget, and the raw provider error text (with
  secret material) reached the log.
"""
import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest

from core import embeddings as emb
from core.rate_limit_retry import _safe_log, with_rate_limit_retry
from experience import writer
from experience.models import (
    ExperienceIngestRequest,
    ExperienceProvenance,
    TestRunEvent as _TestRunEvent,
    ToolCallEvent,
    ToolCallProvenance,
)
from experience.writer import (
    build_experience_provenance_envelope,
    compute_context_hash,
    ingest_experience,
)


def _err(message="slow down"):
    response = MagicMock()
    response.headers = {}
    return openai.RateLimitError(message=message, response=response, body=None)


class _FakeDriver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return SimpleNamespace(records=[])


def _graphiti(driver=None):
    return SimpleNamespace(driver=driver or _FakeDriver())


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(
        "experience.writer.get_config",
        lambda: SimpleNamespace(
            memory=SimpleNamespace(experience_group_id="experience")),
    )


# --- writer: provenance / verdict attestation ---------------------------

def test_complete_run_provenance_without_fields_refused():
    req = ExperienceIngestRequest.model_construct(
        provenance=ExperienceProvenance.model_construct(
            version="experience-provenance-v0", provider=None, model=None,
            runtime_id=None, os_name=None, environment_id=None,
            capability_profile_hash=None, trace_id=None,
            parent_span_id=None, provenance_state="complete"),
        tool_calls=[], repo=None, branch=None, commit=None)
    with pytest.raises(ValueError):
        build_experience_provenance_envelope(req)


def test_complete_tool_provenance_without_fields_refused():
    call = ToolCallEvent.model_construct(
        tool="shell", command=None, args=None, exit_code=0,
        duration_ms=None, stdout=None, stderr=None,
        provenance=ToolCallProvenance.model_construct(
            version="tool-provenance-v0", canonical_tool_id=None,
            tool_version=None, tool_schema_digest=None, capabilities=[],
            permission_scope=[], trace_id=None, parent_span_id=None,
            provenance_state="complete"))
    req = ExperienceIngestRequest.model_construct(
        provenance=None, tool_calls=[call], repo=None, branch=None,
        commit=None)
    with pytest.raises(ValueError):
        build_experience_provenance_envelope(req)


@pytest.mark.parametrize("command", ["", "   ", "...", None])
def test_passed_test_run_without_command_refused_before_writes(command):
    run = _TestRunEvent.model_construct(
        framework="pytest", command=command, passed=True, duration_ms=None,
        summary=None)
    req = ExperienceIngestRequest(
        run_id="run-passed-no-command", status="partial")
    req = req.model_copy(update={"test_runs": [run]})
    graphiti = _graphiti()
    with pytest.raises(ValueError):
        asyncio.run(ingest_experience(graphiti, req))
    assert graphiti.driver.calls == []


@pytest.mark.parametrize("field,value", [
    ("tool", "sh\u0435ll"),          # Cyrillic e in tool name
    ("branch", "fe\u0430ture/x"),    # Cyrillic a in branch
])
def test_mixed_script_tool_and_branch_refused(field, value):
    if field == "tool":
        req = ExperienceIngestRequest.model_construct(
            provenance=None,
            tool_calls=[ToolCallEvent.model_construct(
                tool=value, command=None, args=None, exit_code=0,
                duration_ms=None, stdout=None, stderr=None,
                provenance=None)],
            repo=None, branch=None, commit=None)
        with pytest.raises(ValueError):
            build_experience_provenance_envelope(req)
    else:
        req = ExperienceIngestRequest.model_construct(
            provenance=None, tool_calls=[], repo=None, branch=value,
            commit=None)
        with pytest.raises(ValueError):
            build_experience_provenance_envelope(req)


def test_capabilities_past_cap_refused_not_truncated():
    call = ToolCallEvent.model_construct(
        tool="shell", command=None, args=None, exit_code=0,
        duration_ms=None, stdout=None, stderr=None,
        provenance=ToolCallProvenance.model_construct(
            version="tool-provenance-v0", canonical_tool_id="tool.shell",
            tool_version="1", tool_schema_digest="sha",
            capabilities=[f"cap-{i}" for i in range(65)],
            permission_scope=[], trace_id=None, parent_span_id=None,
            provenance_state="complete"))
    req = ExperienceIngestRequest.model_construct(
        provenance=None, tool_calls=[call], repo=None, branch=None,
        commit=None)
    with pytest.raises(ValueError):
        build_experience_provenance_envelope(req)


def test_stack_past_cap_refused_not_order_dependent():
    stack = {f"k{i:03d}": str(i) for i in range(257)}
    req = ExperienceIngestRequest.model_construct(
        repo=None, project=None, task_type="generic", stack=stack)
    with pytest.raises(ValueError):
        compute_context_hash(req)


class _StubbornDriver:
    async def execute_query(self, query, **kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(30)
        return SimpleNamespace(records=[])


def test_cancellation_swallowing_driver_cannot_attest_ok(monkeypatch):
    monkeypatch.setattr(writer, "_DRIVER_TIMEOUT_S", 0.05)
    req = ExperienceIngestRequest(run_id="run-stubborn-driver")
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(asyncio.wait_for(
            ingest_experience(_graphiti(_StubbornDriver()), req),
            timeout=5))
    assert time.monotonic() - started < 3


class _Stamp(datetime):
    pass


class _LieTZ(tzinfo):
    def utcoffset(self, dt):
        return timedelta(hours=99)

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return "LIE"


@pytest.mark.parametrize("stamp", [
    _Stamp(2026, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=_LieTZ()),
])
def test_datetime_subclass_and_foreign_tz_refused(stamp):
    req = ExperienceIngestRequest(run_id="run-stamp", status="partial")
    req = req.model_copy(update={"started_at": stamp, "ended_at": None})
    graphiti = _graphiti()
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(ingest_experience(graphiti, req))
    assert graphiti.driver.calls == []


# --- embeddings: bounded load + provider timeout ------------------------

def test_cache_load_validates_only_retained_tail_and_logs_truth(
        tmp_path, monkeypatch, caplog):
    cache_file = tmp_path / "cache.json"
    now = datetime.now(timezone.utc).isoformat()
    data = {
        f"fp{i:04d}|model-a": {"embedding": [1.0, 0.0], "created_at": now}
        for i in range(200)
    }
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    calls = {"n": 0}
    real_validate = emb._validate_vector

    def counting(vector):
        calls["n"] += 1
        return real_validate(vector)

    monkeypatch.setattr(emb, "_validate_vector", counting)
    cache = emb.EmbeddingCache(max_size=10, cache_file=cache_file)
    with caplog.at_level(logging.INFO, logger="core.embeddings"):
        asyncio.run(cache._ensure_loaded())
    assert len(cache._cache) == 10
    # Newest retained, oldest dropped.
    assert "fp0199|model-a" in cache._cache
    assert "fp0000|model-a" not in cache._cache
    # Validation bounded by what can be retained (plus dim learning).
    assert calls["n"] <= 30
    assert "Loaded 10 embeddings" in caplog.text


def test_provider_call_has_timeout(monkeypatch):
    class _StubbornEmbeddings:
        async def create(self, input, model):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(30)

    client = SimpleNamespace(embeddings=_StubbornEmbeddings())
    monkeypatch.setattr(emb, "get_async_client", lambda: client)
    monkeypatch.setattr(emb, "PROVIDER_TIMEOUT_SECONDS", 0.05)
    started = time.monotonic()
    result = asyncio.run(asyncio.wait_for(
        emb._fetch_embeddings(["hello"], "model-a"), timeout=5))
    assert result == [None]
    assert time.monotonic() - started < 3


# --- rate_limit_retry: sync callback + secret-free log ------------------

@pytest.mark.asyncio
async def test_sync_callback_cannot_hang_retry():
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _err("Please try again in 0.1s.")
        return "ok"

    def stubborn_sync(sleep_s, attempt):
        time.sleep(4)  # abandoned thread; budget is 1s

    started = time.monotonic()
    result = await asyncio.wait_for(
        with_rate_limit_retry(
            operation, op_name="x", base_sleep=0.1, max_sleep=0.2,
            max_total_sleep=1.0, on_rate_limit=stubborn_sync),
        timeout=5)
    assert result == "ok"
    assert time.monotonic() - started < 3


@pytest.mark.asyncio
async def test_sync_callback_returning_awaitable_still_awaited():
    seen = []

    async def operation():
        if not seen:
            seen.append("op")
            raise _err("Please try again in 0.1s.")
        return "ok"

    def callback(sleep_s, attempt):
        async def _notify():
            seen.append((sleep_s, attempt))
        return _notify()

    assert await with_rate_limit_retry(
        operation, op_name="x", on_rate_limit=callback) == "ok"
    assert seen[1][1] == 1


@pytest.mark.asyncio
async def test_provider_secret_not_logged(caplog):
    secret = "supersecretvalue123"
    op = AsyncMock(side_effect=[
        _err(f"Please try again in 0.1s. api_key={secret}"), "ok"])
    with caplog.at_level(logging.WARNING, logger="core.rate_limit_retry"):
        assert await with_rate_limit_retry(
            lambda: op(), op_name="x") == "ok"
    assert secret not in caplog.text
    assert secret not in _safe_log(f"op api_key={secret}")
    assert secret not in _safe_log(f"Bearer {secret}")
