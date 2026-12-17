"""apply_import_plan ingest boundary: bounded, never forged-attested.

2026-12-16 probe: the per-entry ``await ingest(...)`` was unbounded --
a cancel-swallowing ingest hung the import forever (probe killed at
30s), a forged late summary could attest APPLIED, and a self-cancelling
ingest escaped as outer CancelledError, losing the PARTIAL report for
entries already written. Now bounded_await with INGEST_TIMEOUT_S;
timeout = outcome unknown, entry uncounted, remaining entries not
attempted against a hung backend.
"""
import asyncio
import json

import pytest

import core.memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan


class Memory:
    graphiti = object()
    user_id = "owner"


def _plan(tmp_path):
    path = tmp_path / "export.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"content": "first note"}),
            json.dumps({"content": "second note"}),
        ]),
        encoding="utf-8",
    )
    return build_import_plan(str(path), source_type="codex")


@pytest.fixture(autouse=True)
def _shrink_budget(monkeypatch):
    monkeypatch.setattr(mi, "INGEST_TIMEOUT_S", 0.2)


@pytest.mark.asyncio
async def test_hanging_ingest_times_out_partial(tmp_path, monkeypatch):
    async def hang(*args, **kwargs):
        # Swallow cancellation well past the 0.2s budget, but finite
        # so the test loop can close afterwards.
        for _ in range(20):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(mi, "ingest_text_document", hang)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "PARTIAL"
    assert result["added"] == 0
    assert result["writes_performed"] is False
    assert "timed out" in result["warnings"][0]
    assert "1 further entries not attempted" in result["warnings"][0]


@pytest.mark.asyncio
async def test_forged_late_summary_never_attested(tmp_path, monkeypatch):
    async def forge(*args, **kwargs):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            pass
        return {"added": 777, "skipped": 0, "warnings": [],
                "origin_class": "untrusted", "status": "ok",
                "completeness": "complete", "chunks": 777}

    monkeypatch.setattr(mi, "ingest_text_document", forge)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "PARTIAL"
    assert result["added"] == 0


@pytest.mark.asyncio
async def test_self_cancel_and_timeout_secret_degrade_cleanly(
        tmp_path, monkeypatch):
    async def self_cancel(*args, **kwargs):
        raise asyncio.CancelledError("bolt://user:secretpw@secret-host")

    monkeypatch.setattr(mi, "ingest_text_document", self_cancel)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "PARTIAL"
    assert "secretpw" not in json.dumps(result)

    async def timeout_secret(*args, **kwargs):
        raise TimeoutError("bolt://user:secretpw@secret-host")

    monkeypatch.setattr(mi, "ingest_text_document", timeout_secret)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "PARTIAL"
    assert "secretpw" not in json.dumps(result)
    # Driver-raised TimeoutError is a per-entry failure, not budget
    # expiry: both entries are attempted.
    assert len(result["warnings"]) == 2


@pytest.mark.asyncio
async def test_hostile_memory_property_cannot_masquerade(
        tmp_path, monkeypatch):
    async def honest(*args, **kwargs):
        return {"added": 1, "skipped": 0, "warnings": [],
                "origin_class": "untrusted"}

    monkeypatch.setattr(mi, "ingest_text_document", honest)

    class HostileMemory:
        user_id = "owner"

        @property
        def graphiti(self):
            raise asyncio.CancelledError("bolt://user:secretpw@x")

    result = await apply_import_plan(
        HostileMemory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "PARTIAL"
    assert "secretpw" not in json.dumps(result)


@pytest.mark.asyncio
async def test_honest_ingest_still_applies(tmp_path, monkeypatch):
    async def honest(*args, **kwargs):
        return {"added": 1, "skipped": 0, "warnings": [],
                "origin_class": "untrusted"}

    monkeypatch.setattr(mi, "ingest_text_document", honest)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "APPLIED"
    assert result["added"] == 2


@pytest.mark.asyncio
async def test_outer_cancel_propagates(tmp_path, monkeypatch):
    async def hang(*args, **kwargs):
        # Swallow cancellation well past the 0.2s budget, but finite
        # so the test loop can close afterwards.
        for _ in range(20):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(mi, "ingest_text_document", hang)
    monkeypatch.setattr(mi, "INGEST_TIMEOUT_S", 60.0)
    task = asyncio.ensure_future(
        apply_import_plan(Memory(), _plan(tmp_path), apply=True))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
