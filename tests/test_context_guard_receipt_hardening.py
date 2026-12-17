"""Context-guard receipt honesty: failed scopes, mutated receipts, persist gate.

Probed 2026-12-15: a Cyrillic look-alike "ОK" (or "SUCCESS") status with
failed scopes was attested clean; an endless source_ids generator hung
list(); a mutated receipt crashed recall_guard_fields or attested a bare
string's characters as source ids; persist wrote recall metadata onto
deleted/quarantined or duplicated episodes with an unvalidated uuid.
"""
from __future__ import annotations

import hashlib
import itertools

import pytest

from core.context_guard import (
    build_context_receipt,
    persist_recall_guard_metadata,
    recall_guard_fields,
)
from core.types import ContextResult

CYR_O = "\u041e"  # Cyrillic О, look-alike of Latin O


def _ctx(**kw):
    base = dict(text="memory", token_estimate=2, sources={"episodes": 1})
    base.update(kw)
    return ContextResult(**base)


def _receipt(**kw):
    return build_context_receipt(query="q", context=_ctx(), **kw)


@pytest.mark.parametrize("status", [CYR_O + "K", "SUCCESS", "ok"])
def test_failed_scopes_downgrade_healthy_looking_status(status):
    ctx = _ctx(failed_scopes=["knowledge"])
    receipt = build_context_receipt(query="q", context=ctx, status=status, reason="r")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "failed scopes: knowledge" in receipt.reason


def test_failed_scopes_named_even_under_error_status():
    ctx = _ctx(failed_scopes=["knowledge"])
    receipt = build_context_receipt(
        query="q", context=ctx, status="DEGRADED_TIMEOUT", reason="slow")
    assert receipt.status == "DEGRADED_TIMEOUT"
    assert "failed scopes: knowledge" in receipt.reason


def test_endless_source_ids_hit_bound_not_hang():
    with pytest.raises(ValueError, match="receipt bound"):
        build_context_receipt(
            query="q", context=_ctx(),
            source_ids=(f"id-{i}" for i in itertools.count()))


def test_dirty_source_ids_dropped_not_attested_or_crashing():
    receipt = build_context_receipt(
        query="q", context=_ctx(),
        source_ids=["ep-1", "bad\nFORGED", "x" * 600, "two words", " ep-2 "])
    # Padded " ep-2 " is refused, not cleaned into an identity that
    # was never rendered in that form (identity policy, 2026-12-15).
    assert receipt.source_ids == ["ep-1"]


def test_chunked_digest_matches_whole_text_incl_surrogates():
    text = "а" * 70_000 + "\ud800" + "tail"
    receipt = build_context_receipt(query="q", context=_ctx(text=text))
    expected = hashlib.sha256(
        text.encode("utf-8", "replace")).hexdigest()
    assert receipt.context_sha256 == expected


def test_mutated_receipt_neither_crashes_nor_attests_garbage():
    receipt = _receipt()
    object.__setattr__(receipt, "token_estimate", "many")
    assert recall_guard_fields(receipt)["recall_derived"] is False

    receipt = _receipt()
    object.__setattr__(receipt, "source_counts", None)
    assert recall_guard_fields(receipt)["recall_derived"] is False

    receipt = _receipt()
    object.__setattr__(receipt, "source_ids", "abc")
    object.__setattr__(receipt, "context_sha256", "not-a-digest\nFORGED")
    fields = recall_guard_fields(receipt)
    # Strengthened 2026-12-16: derived requires a real non-empty
    # context digest; a forged digest attests no recall exposure.
    assert fields["recall_derived"] is False
    assert fields["recall_source_ids"] == []  # never per-character
    assert fields["recall_context_sha256"] is None


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records
        self.calls = []

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


@pytest.mark.asyncio
@pytest.mark.parametrize("uuid", [" ep-1", "ep 1", "ep\n1", "", "x" * 600])
async def test_persist_refuses_inexact_episode_uuid(uuid):
    graphiti = _Graphiti([{"uuid": uuid}])
    with pytest.raises(ValueError, match="exact inert id"):
        await persist_recall_guard_metadata(
            graphiti, episode_uuid=uuid, context_receipt=_receipt())
    assert graphiti.driver.calls == []  # refused before any query


@pytest.mark.asyncio
async def test_persist_gates_on_unique_visible_episode():
    graphiti = _Graphiti([{"uuid": "ep-1"}])
    result = await persist_recall_guard_metadata(
        graphiti, episode_uuid="ep-1", context_receipt=_receipt())
    assert result["recall_derived"] is True
    query = graphiti.driver.calls[-1][0]
    assert "size(episodes) = 1" in query
    assert "coalesce(e.deleted, false) = false" in query
    assert "coalesce(e.erasure_quarantined, false) = false" in query

    # Erased/quarantined/ambiguous target: no record back, honest refusal.
    graphiti = _Graphiti([])
    with pytest.raises(LookupError, match="erased or quarantined"):
        await persist_recall_guard_metadata(
            graphiti, episode_uuid="ep-1", context_receipt=_receipt())
