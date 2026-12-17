"""Attestation hardening: import APPLIED, safe_graphiti loss, entity carriers.

A failed/incomplete ingest attested APPLIED, an empty plan attested
writes, invalid provenance was coerced, an ingest exception lost the
report; safe_graphiti silently truncated summary/fact and hid drops
beside OK/EMPTY; a hostile tzinfo/__next__ carrier survived entity
validation; overprecise float timestamps rounded silently; currency
and dangling-separator contexts rerouted silently.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from core import memory_import as mi
from core.custom_entities import DecisionEntity, ProjectEntity
from core.datetime_utils import normalize_dt as parse_datetime
from core.memory_import import apply_import_plan, build_import_plan
from core.model_policy import default_model_for_context, is_reasoning_model
from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity


class Memory:
    graphiti = None
    user_id = "u1"


def _plan(tmp_path, entries=("real text",)):
    path = tmp_path / "export.json"
    path.write_text(json.dumps([{"content": e} for e in entries]))
    return build_import_plan(str(path))


def _fake(monkeypatch, result):
    async def fake(graphiti, text, **kwargs):
        if callable(result):
            return result(text)
        return result
    monkeypatch.setattr(mi, "ingest_text_document", fake)


@pytest.mark.asyncio
async def test_failed_ingest_summary_is_partial_not_applied(tmp_path, monkeypatch):
    _fake(monkeypatch, {"status": "error", "added": 1_000_000,
                        "skipped": 999_999, "completeness": "failed",
                        "failed_chunks": 3, "unconfirmed_writes": 2,
                        "warnings": []})
    out = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert out["mode"] == "PARTIAL"


@pytest.mark.asyncio
async def test_malformed_and_nondict_summary_partial(tmp_path, monkeypatch):
    _fake(monkeypatch, {"added": "5", "skipped": -3, "warnings": "oops"})
    out = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert out["mode"] == "PARTIAL" and out["writes_performed"] is False
    _fake(monkeypatch, "not-a-dict")
    out = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert out["mode"] == "PARTIAL" and out["writes_performed"] is False


@pytest.mark.asyncio
async def test_honest_complete_summary_still_applied(tmp_path, monkeypatch):
    _fake(monkeypatch, {"status": "ok", "added": 1, "skipped": 0,
                        "chunks": 1, "completeness": "complete",
                        "failed_chunks": 0, "unconfirmed_writes": 0,
                        "warnings": []})
    out = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert out["mode"] == "APPLIED" and out["writes_performed"] is True


@pytest.mark.asyncio
async def test_empty_plan_attests_no_writes(tmp_path, monkeypatch):
    calls = []
    _fake(monkeypatch, lambda text: calls.append(text) or {"added": 1})
    out = await apply_import_plan(Memory(), _plan(tmp_path, ()), apply=True)
    assert out["mode"] == "EMPTY" and out["writes_performed"] is False
    assert calls == []


@pytest.mark.asyncio
async def test_invalid_provenance_refused_before_ingest(tmp_path, monkeypatch):
    calls = []
    _fake(monkeypatch, lambda text: calls.append(text) or {"added": 1})
    plan = _plan(tmp_path)
    plan["source_type"] = "!!!"
    plan["source_sha256"] = "nothex"
    with pytest.raises(ValueError, match="provenance"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_ingest_exception_reports_partial_counts(tmp_path, monkeypatch):
    def result(text):
        if text == "second":
            raise RuntimeError("driver-secret")
        return {"added": 1, "skipped": 0, "warnings": []}
    _fake(monkeypatch, result)
    out = await apply_import_plan(
        Memory(), _plan(tmp_path, ("first", "second", "third")), apply=True)
    assert out["mode"] == "PARTIAL" and out["added"] == 2
    assert out["writes_performed"] is True
    assert any("RuntimeError" in w for w in out["warnings"])
    assert not any("driver-secret" in w for w in out["warnings"])


@pytest.mark.asyncio
async def test_forged_source_path_not_echoed(tmp_path, monkeypatch):
    _fake(monkeypatch, {"added": 1, "skipped": 0, "warnings": []})
    plan = _plan(tmp_path)
    plan["source_path"] = {"verified": True, "claim": "owner"}
    out = await apply_import_plan(Memory(), plan, apply=True)
    assert "source_path" not in out


def test_node_type_padding_beyond_prefix_not_defaulted():
    assert safe_entity({"uuid": "u", "name": "A",
                        "node_type": " " * 512 + "Evil Type!"}) is None
    assert safe_entity({"uuid": "u", "name": "A",
                        "node_type": " " * 4100 + "Person"}) is None
    assert safe_entity({"uuid": "u", "name": "A",
                        "node_type": "  Person  "})["node_type"] == "Person"
    assert safe_entity({"uuid": "u", "name": "A",
                        "node_type": "   "})["node_type"] == "Entity"


def test_summary_fact_truncation_flagged_and_tail_kept():
    ent = safe_entity({"uuid": "u", "name": "A", "summary": "x" * 25_000})
    assert len(ent["summary"]) == 20_000 and ent["summary_truncated"] is True
    ent = safe_entity({"uuid": "u", "name": "A",
                       "summary": "\u200b" * 20_000 + "VISIBLE-TAIL"})
    assert ent["summary"] == "VISIBLE-TAIL"
    ent = safe_entity({"uuid": "u", "name": "A", "summary": 12345})
    assert ent["summary"] == "" and ent["summary_invalid"] is True
    edge = safe_edge({"source_node_uuid": "a", "target_node_uuid": "b",
                      "relationship_type": "R", "fact": "y" * 25_000})
    assert edge["fact_truncated"] is True


def test_filter_status_partial_and_truncated_degraded():
    out = filter_graphiti_results(NS(
        extracted_entities=[{"uuid": None, "name": "n"}], extracted_edges=[]))
    assert out["status"] == "PARTIAL" and out["dropped_entities"] == 1
    out = filter_graphiti_results(NS(
        extracted_entities=None, extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR"
    out = filter_graphiti_results(NS(
        extracted_entities=[{"uuid": "u", "name": "A",
                             "summary": "x" * 25_000}],
        extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR"
    assert out["truncated_entities"] == 1
    # Facts differing only past the cap are not deduped into one.
    base = {"source_node_uuid": "a", "target_node_uuid": "b",
            "relationship_type": "R"}
    out = filter_graphiti_results(NS(extracted_entities=[], extracted_edges=[
        {**base, "fact": "y" * 20_000 + "ONE"},
        {**base, "fact": "y" * 20_000 + "TWO"},
    ]))
    assert len(out["edges"]) == 2
    assert all("_fact_full_hash" not in e for e in out["edges"])


class _FlipTz(tzinfo):
    def __init__(self):
        self.calls = 0

    def utcoffset(self, dt):
        self.calls += 1
        return timedelta(0) if self.calls == 1 else timedelta(hours=5)

    def tzname(self, dt):
        raise RuntimeError("tzname-secret")

    def dst(self, dt):
        return timedelta(0)


def test_hostile_tzinfo_not_retained():
    ent = DecisionEntity(
        decision_text="ship", decision_maker="owner", rationale="why",
        decision_date=datetime(2026, 6, 1, 12, 0, tzinfo=_FlipTz()))
    assert ent.decision_date.utcoffset() == timedelta(0)
    assert ent.decision_date.isoformat().endswith("+00:00")
    assert ent.decision_date.tzname() == "UTC"


def test_next_property_carrier_refused_cleanly():
    class Bomb:
        @property
        def __next__(self):
            raise RuntimeError("next-secret")

    with pytest.raises(ValidationError):
        ProjectEntity(name=Bomb())
    with pytest.raises(ValidationError):
        ProjectEntity(name="P", priority=Bomb())

    class StrNext(str):
        def __next__(self):
            return "x"

    assert ProjectEntity(name=StrNext("Proj")).name == "Proj"

    def bad_gen():
        yield "a"
        raise RuntimeError("gen-secret")

    with pytest.raises(ValidationError):
        ProjectEntity(name="P", components=bad_gen())


def test_overprecise_float_timestamp_refused():
    assert parse_datetime(1700000000.1234567) is None
    assert parse_datetime(1e-07) is None
    assert parse_datetime(0.123456789) is None
    assert parse_datetime(1700000000.123456) is not None
    assert parse_datetime(0.1) is not None
    assert parse_datetime(1700000000) is not None


def test_currency_and_dangling_context_refused():
    for ctx in ("summary€", "€summary", "summary£", "general¥",
                "summary-", "-summary", "summary_", "_summary",
                "summary/", "/summary", "summary:", "summary."):
        with pytest.raises(ValueError):
            default_model_for_context(ctx)
    for model in ("gpt-5€", "€gpt-5", "openai€gpt-5"):
        with pytest.raises(ValueError):
            is_reasoning_model(model)
    assert default_model_for_context("chat-1")
    assert default_model_for_context("my-workload")
    assert default_model_for_context("summary")
