"""context_guard visible-base / healthy-fold hardening (2026-12-16).

Probed: a bare "$"/"€"/"..."/"!!!" (Sc/Po, no letter/digit/So base)
attested as a phantom source id, status/mode token, failed-scope name
and source-count key in the receipt, although sibling modules already
refuse punctuation/currency-only identities. And a healthy-looking
status carrying a combining mark ("OK"+Mc-virama/Mn/Me) over a real
failed scope attested merely UNKNOWN instead of DEGRADED_PARTIAL,
because the healthy fold stripped blank glyphs/VS but not combining
marks. Visible Mc vowel signs, emoji and "$100" stay legitimate.
"""
from __future__ import annotations

import pytest

from core.context_guard import build_context_receipt, degraded_context
from core.types import ContextResult

PHANTOMS = ["$", "€", "£", "...", "!!!", "---", "+++", "===", "///",
            "^", "~", "|", "$€", ".-"]
HONEST = ["ep-1", "Велан", "café", "a\u093e", "☀", "🧠", "$100", "42"]
COMBINING = ["\ua953", "\u0301", "\u20d0", "\u20e5", "\ufe0f", "\u2800"]


def _ctx(**kw):
    ctx = ContextResult(
        text=kw.pop("text", "hi"), token_estimate=5,
        sources=kw.pop("sources", {"episodes": 1}))
    for key, value in kw.items():
        object.__setattr__(ctx, key, value)
    return ctx


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_not_attested_as_source_id(phantom):
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=[phantom, "ep-1"])
    assert receipt.source_ids == ["ep-1"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_not_attested_as_token_or_count_key(phantom):
    receipt = build_context_receipt(
        query="q", context=_ctx(sources={phantom: 3, "episodes": 1}),
        status=phantom, requested_mode=phantom, effective_mode=phantom)
    assert receipt.status == "UNKNOWN"
    assert receipt.requested_mode == "auto"
    assert receipt.effective_mode == "unknown"
    assert receipt.source_counts == {"episodes": 1}


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_failed_scope_degrades_as_unknown(phantom):
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=[phantom]), status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "unknown" in receipt.reason
    assert phantom not in receipt.reason


@pytest.mark.parametrize("mark", COMBINING)
@pytest.mark.parametrize("healthy", ["OK", "SUCCESS", "HEALTHY"])
def test_combining_healthy_status_downgraded_over_failure(mark, healthy):
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=["personal"]),
        status=healthy + mark)
    assert receipt.status == "DEGRADED_PARTIAL"


@pytest.mark.parametrize("mark", COMBINING)
def test_combining_healthy_degraded_context_not_clean(mark):
    empty = degraded_context(
        query="q", status="OK" + mark, reason="x", max_tokens=1)
    assert empty.receipt.status == "DEGRADED_ERROR"


@pytest.mark.parametrize("honest", HONEST)
def test_honest_ids_still_attested(honest):
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=[honest])
    assert receipt.source_ids == [honest]
