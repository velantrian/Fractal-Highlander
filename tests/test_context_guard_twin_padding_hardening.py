"""context_guard twin/padding hardening (2026-12-15).

Probed: 32 dirty failed_scopes hid a real failure behind the scan cap
and attested OK; fullwidth/NFD/variation-selector source ids minted
parallel identities; a dirty/overlong status or mode crashed the
fail-soft receipt at the types boundary; padded source-count keys
crashed it too, twin keys attested, dirty padding hid real counts;
a truncation marker quoted in memory attested truncation;
degraded_context(status="OK") attested healthy on empty context;
persist accepted a returned row for another uuid / a twin uuid and
had no driver timeout.
"""
from __future__ import annotations

import asyncio

import pytest

from core.context_guard import (
    build_context_receipt,
    degraded_context,
    persist_recall_guard_metadata,
    recall_guard_fields,
)
from core.types import ContextReceipt, ContextResult


def _ctx(**kw):
    ctx = ContextResult(
        text=kw.pop("text", "hi"), token_estimate=5,
        sources=kw.pop("sources", {"episodes": 1}))
    for key, value in kw.items():
        object.__setattr__(ctx, key, value)
    return ctx


def test_dirty_padding_cannot_hide_failed_scope():
    ctx = _ctx(failed_scopes=["\x00bad"] * 32 + ["personal"])
    receipt = build_context_receipt(query="q", context=ctx, status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "personal" in receipt.reason


def test_unnamed_failure_still_degrades():
    ctx = _ctx(failed_scopes=["\x00bad"])
    receipt = build_context_receipt(query="q", context=ctx, status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "unknown" in receipt.reason


def test_twin_and_padded_source_ids_not_attested():
    receipt = build_context_receipt(
        query="q", context=_ctx(),
        source_ids=["abc", "ａｂｃ", " abc ", "abc\ufe0f", "cafe\u0301"])
    assert receipt.source_ids == ["abc"]


def test_dirty_status_and_mode_do_not_crash_receipt():
    receipt = build_context_receipt(
        query="q", context=_ctx(), status="OK\nFORGED",
        requested_mode="a" * 100, effective_mode="x\n y")
    assert receipt.status == "UNKNOWN"
    assert receipt.requested_mode == "auto"
    assert receipt.effective_mode == "unknown"


def test_fullwidth_healthy_status_not_attested_over_failure():
    ctx = _ctx(failed_scopes=["personal"])
    receipt = build_context_receipt(query="q", context=ctx, status="ＯＫ")
    assert receipt.status != "ＯＫ"
    assert receipt.status in {"UNKNOWN", "DEGRADED_PARTIAL"}


def test_source_count_twin_keys_dropped_not_crash_and_padding_scanned():
    sources = {" episodes ": 5, "ｅｐｉｓｏｄｅｓ": 7,
               "episodes\ufe0f": 9, "episodes": 3}
    receipt = build_context_receipt(query="q", context=_ctx(sources=sources))
    assert receipt.source_counts == {"episodes": 3}
    padded = {f"\x00{i}": 1 for i in range(256)}
    padded["episodes"] = 4
    receipt = build_context_receipt(query="q", context=_ctx(sources=padded))
    assert receipt.source_counts == {"episodes": 4}


def test_quoted_truncation_marker_is_content_not_truncation():
    receipt = build_context_receipt(
        query="q", context=_ctx(text="quoted [Контекст обрезан по лимиту] end"))
    assert receipt.truncated is False
    receipt = build_context_receipt(
        query="q", context=_ctx(text="body\n[Контекст обрезан по лимиту]"))
    assert receipt.truncated is True


def test_degraded_context_never_attests_healthy():
    for status in ("OK", "SUCCESS", "HEALTHY"):
        ctx = degraded_context(query="q", status=status, reason="x",
                               max_tokens=10)
        assert ctx.receipt.status == "DEGRADED_ERROR"
    ctx = degraded_context(query="q", status="SKIPPED", reason="x",
                           max_tokens=10)
    assert ctx.receipt.status == "SKIPPED"


def test_recall_guard_fields_drop_twin_ids():
    receipt = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"episodes": 1},
        source_ids=["abc"], context_sha256="a" * 64,
        query_sha256="b" * 64)
    object.__setattr__(receipt, "source_ids",
                       ["abc", "ａｂｃ", "abc\ufe0f"])
    fields = recall_guard_fields(receipt)
    # Strengthened 2026-12-16: twin ids smuggled in by tampering break
    # the receipt seal; the guard attests nothing from it.
    assert fields["recall_derived"] is False
    assert fields["recall_source_ids"] == []


class _Result:
    def __init__(self, records):
        self.records = records


def _graphiti(records):
    class _Driver:
        async def execute_query(self, query, **params):
            return _Result(records)
    return type("G", (), {"driver": _Driver()})()


def test_persist_refuses_other_uuid_and_twin_uuid():
    with pytest.raises(LookupError):
        asyncio.run(persist_recall_guard_metadata(
            _graphiti([{"uuid": "other"}]), episode_uuid="real",
            context_receipt=None))
    with pytest.raises(LookupError):
        asyncio.run(persist_recall_guard_metadata(
            _graphiti([{"uuid": "real"}, {"uuid": "real"}]),
            episode_uuid="real", context_receipt=None))
    with pytest.raises(ValueError):
        asyncio.run(persist_recall_guard_metadata(
            _graphiti([{"uuid": "ｒｅａｌ"}]), episode_uuid="ｒｅａｌ",
            context_receipt=None))
    result = asyncio.run(persist_recall_guard_metadata(
        _graphiti([{"uuid": "real"}]), episode_uuid="real",
        context_receipt=None))
    assert result["episode_uuid"] == "real"
