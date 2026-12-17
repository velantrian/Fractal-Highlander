"""Receipt reason cap must not silently tail-cut provenance (2026-12-16).

Red probe (hidden_files/context-guard-reason-cap-probe-2026-12-16-2135.py):
HOLES=9 -- a long caller reason erased the appended "failed scopes" and
"source counts truncated" suffixes at the 2000-char ContextReceipt cap;
32 long failed scopes named only 30 plus a partial 31st; an over-1M
caller reason vanished; direct ContextReceipt truncation was silent.
Fix: shared cap constant, provenance assembled first with reserved
space, omission counted, truncation marked under the seal.
"""
from __future__ import annotations

import pytest

from core.context_guard import build_context_receipt
from core.types import (
    MAX_CONTEXT_RECEIPT_REASON_CHARS,
    REASON_TRUNCATED_MARKER,
    ContextReceipt,
    ContextResult,
)


def _ctx(**kw):
    base = dict(text="memory", token_estimate=2, sources={"episodes": 1})
    base.update(kw)
    return ContextResult(**base)


def test_long_reason_keeps_failed_scope_and_marks_truncation():
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["knowledge"]),
        status="OK", reason="x" * 5000)
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.reason.endswith("failed scopes: knowledge")
    assert REASON_TRUNCATED_MARKER in receipt.reason
    assert len(receipt.reason) <= MAX_CONTEXT_RECEIPT_REASON_CHARS
    receipt._validate()


@pytest.mark.parametrize("n", [1964, 1970, 2000, 2100, 100_000])
def test_boundary_reasons_keep_failed_scope(n):
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["knowledge"]),
        status="OK", reason="y" * n)
    assert "failed scopes: knowledge" in receipt.reason
    assert len(receipt.reason) <= MAX_CONTEXT_RECEIPT_REASON_CHARS


def test_fitting_reason_is_byte_identical_to_before():
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["knowledge"]),
        status="OK", reason="y" * 1964)
    assert receipt.reason == "y" * 1964 + "; failed scopes: knowledge"
    assert REASON_TRUNCATED_MARKER not in receipt.reason


def test_counts_truncated_flag_survives_long_reason():
    sources = {f"k{i}": 1 for i in range(300)}
    receipt = build_context_receipt(
        query="q", context=_ctx(sources=sources),
        status="OK", reason="z" * 5000)
    assert receipt.reason.endswith("source counts truncated at 256 keys")
    assert REASON_TRUNCATED_MARKER in receipt.reason


def test_both_provenance_parts_survive_long_reason():
    sources = {f"k{i}": 1 for i in range(300)}
    receipt = build_context_receipt(
        query="q", context=_ctx(sources=sources, failed_scopes=["graph"]),
        status="OK", reason="z" * 5000)
    assert "failed scopes: graph" in receipt.reason
    assert "source counts truncated at 256 keys" in receipt.reason
    assert len(receipt.reason) <= MAX_CONTEXT_RECEIPT_REASON_CHARS


def test_many_long_scopes_count_omission_never_partial_name():
    scopes = [f"scope-{i:02d}-" + "s" * 54 for i in range(32)]
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=scopes), status="OK", reason="")
    named = [s for s in scopes if s in receipt.reason]
    assert len(named) == 30
    assert receipt.reason.endswith("+2 more failed scopes not named")
    assert len(receipt.reason) <= MAX_CONTEXT_RECEIPT_REASON_CHARS


def test_short_caller_reason_survives_many_long_scopes():
    scopes = [f"scope-{i:02d}-" + "s" * 54 for i in range(32)]
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=scopes),
        status="OK", reason="slow")
    assert receipt.reason.startswith("slow; failed scopes: ")
    assert "more failed scopes not named" in receipt.reason


def test_over_bound_caller_reason_named_not_vanished():
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["knowledge"]),
        status="OK", reason="w" * 1_000_001)
    assert receipt.reason == (
        f"{REASON_TRUNCATED_MARKER}; failed scopes: knowledge")


def test_long_reason_without_provenance_marks_truncation():
    receipt = build_context_receipt(
        query="q", context=_ctx(), status="OK", reason="x" * 5000)
    assert receipt.reason.endswith(REASON_TRUNCATED_MARKER)
    assert len(receipt.reason) == MAX_CONTEXT_RECEIPT_REASON_CHARS


def test_direct_receipt_truncation_named_and_sealed():
    receipt = ContextReceipt(reason="v" * 5000)
    assert len(receipt.reason) == MAX_CONTEXT_RECEIPT_REASON_CHARS
    assert receipt.reason.endswith(REASON_TRUNCATED_MARKER)
    receipt._validate()


def test_direct_receipt_content_beyond_scan_head_named():
    receipt = ContextReceipt(reason=" " * 25_000 + "important")
    assert receipt.reason == REASON_TRUNCATED_MARKER
    blank_only = ContextReceipt(reason=" " * 25_000)
    assert blank_only.reason == ""


def test_controls_short_reasons_exact():
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["knowledge"]),
        status="OK", reason="slow")
    assert receipt.reason == "slow; failed scopes: knowledge"
    plain = build_context_receipt(
        query="q", context=_ctx(), status="OK", reason="fine")
    assert plain.reason == "fine"
    assert ContextReceipt(reason="short").reason == "short"
