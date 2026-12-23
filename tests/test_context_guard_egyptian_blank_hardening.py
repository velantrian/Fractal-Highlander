"""Egyptian-blank / null-notehead twins in context_guard receipts.

Sibling modules already refuse Egyptian full/half blank
(U+13441/U+13442, Lo) and the musical null notehead (U+1D159, So),
which render as nothing.  Probed 2026-12-16: context_guard's local
blank set lacked them -- "ep1"+blank attested a parallel source id,
a blank alone attested a phantom id (Lo/So pass the visible-base
check), "personal"+blank named a twin failed scope, an
"episodes"+blank source-count key minted a parallel partition, and
worst, status "OK"+blank over a real failed scope was NOT downgraded
to DEGRADED_PARTIAL (the healthy fold kept the blank), while
degraded_context attested the healthy-looking "OK"+blank outright.
Visible Egyptian lost sign U+13443 and the real notehead U+1D158
stay legitimate.
"""
import pytest

from core.context_guard import (
    _clean_failed_scopes,
    _fold_healthy,
    _inert_id,
    _inert_token,
    build_context_receipt,
    degraded_context,
)
from core.types import ContextResult
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]


@pytest.mark.parametrize("glyph", _BLANKS)
def test_source_id_blank_twin_refused(glyph):
    assert _inert_id("ep1" + glyph) is None
    assert _inert_id("ep" + glyph + "1") is None
    assert _inert_id(glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_status_token_blank_twin_falls_back(glyph):
    assert _inert_token("OK" + glyph, "UNKNOWN", upper=True) == "UNKNOWN"
    assert _fold_healthy("OK" + glyph) == "OK"


@pytest.mark.parametrize("glyph", _BLANKS)
def test_failed_scope_blank_twin_unnamed(glyph):
    assert _clean_failed_scopes(["personal" + glyph]) == ["unknown"]
    assert _clean_failed_scopes([glyph]) == ["unknown"]


@pytest.mark.parametrize("glyph", _BLANKS)
def test_receipt_blank_twins_not_attested(glyph):
    # Mutated after construction: the types boundary now refuses these
    # spellings outright, the receipt must still not attest them.
    ctx = ContextResult(text="x", token_estimate=5,
                        sources={"episodes": 2}, source_ids=["ep1"])
    ctx.sources = {"episodes" + glyph: 3, "episodes": 2}
    ctx.source_ids = ["ep1" + glyph, "ep1"]
    ctx.failed_scopes = ["personal" + glyph]
    receipt = build_context_receipt(query="q", context=ctx,
                                    status="OK" + glyph)
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.source_ids == ["ep1"]
    assert receipt.source_counts == {"episodes": 2}
    assert "unknown" in receipt.reason


@pytest.mark.parametrize("glyph", _BLANKS)
def test_degraded_never_healthy_blank_twin(glyph):
    result = degraded_context(query="q", status="OK" + glyph,
                              reason="", max_tokens=10)
    assert result.receipt.status == "DEGRADED_ERROR"


def test_visible_egyptian_and_notehead_stay_legal():
    assert _inert_id(f"ep{LOST_SIGN}") == f"ep{LOST_SIGN}"
    assert _inert_id("ep\U0001d158") == "ep\U0001d158"
    assert _clean_failed_scopes(["personal"]) == ["personal"]
    ctx = ContextResult(text="x", token_estimate=5,
                        sources={"episodes": 2}, source_ids=["ep1"])
    receipt = build_context_receipt(query="q", context=ctx, status="OK")
    assert receipt.status == "OK"
