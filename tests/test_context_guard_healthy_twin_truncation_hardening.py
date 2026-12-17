"""Greek/Armenian/Coptic/Cherokee healthy-status twins and a homoglyph
truncation marker must not slip past context_guard (2026-12-16).

"ΟK" (Greek Omicron) beside a real failed scope read as healthy to a
human but attested merely UNKNOWN instead of DEGRADED_PARTIAL; the
Cyrillic fold existed, other confusable scripts did not. Likewise a
truncation marker with a smuggled Latin "e" attested truncated=False.
"""
import pytest

from core.context_guard import build_context_receipt, degraded_context
from core.types import ContextResult

HEALTHY_TWINS = [
    "ΟK", "OΚ", "SUϹϹEEDED", "SUϹϹESS", "ՕK", "ՏUCCESS",
    "HEΑLTHY", "ⲞK", "OⲔ", "ᎾK", "OᏦ", "ꓳK",
]


def _ctx(failed=("personal",), text="hello"):
    ctx = ContextResult(text=text, token_estimate=5,
                        sources={"episodes": 1})
    ctx.failed_scopes = list(failed)
    return ctx


@pytest.mark.parametrize("status", HEALTHY_TWINS)
def test_healthy_twin_downgrades_beside_failed_scope(status):
    receipt = build_context_receipt(query="q", context=_ctx(),
                                    status=status)
    assert receipt.status == "DEGRADED_PARTIAL"


@pytest.mark.parametrize("status", HEALTHY_TWINS)
def test_healthy_twin_never_attests_degraded_context(status):
    result = degraded_context(query="q", status=status, reason="x",
                              max_tokens=1)
    assert result.receipt.status == "DEGRADED_ERROR"


def test_honest_statuses_unchanged():
    assert build_context_receipt(
        query="q", context=_ctx(), status="OK").status == "DEGRADED_PARTIAL"
    assert build_context_receipt(
        query="q", context=_ctx(failed=()), status="OK").status == "OK"
    assert build_context_receipt(
        query="q", context=_ctx(), status="ERROR").status == "ERROR"


@pytest.mark.parametrize("text", [
    "text [Контекст обрезан по лимиту]",
    "text [Контeкст обрезан по лимиту]",
    "text [Контекст oбрезан по лимиту]",
    "text 【Контекст обрезан по лимиту】",
    "text [Контекст обрезан по лимиту ]",
])
def test_truncation_marker_twins_detected(text):
    receipt = build_context_receipt(
        query="q", context=_ctx(failed=(), text=text), status="OK")
    assert receipt.truncated is True


def test_quoted_marker_inside_text_is_not_truncation():
    receipt = build_context_receipt(
        query="q",
        context=_ctx(failed=(),
                     text="[Контекст обрезан по лимиту] and more text"),
        status="OK")
    assert receipt.truncated is False
