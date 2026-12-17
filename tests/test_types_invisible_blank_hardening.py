"""types/context_guard invisible-blank hardening (2026-12-15).

Probed: braille-blank/private-use/noncharacter suffixes passed the
strict types boundary, so "u1\\u2800" minted a parallel provenance id,
"personal\\u2800" a parallel failed scope, "episodes\\u2800" a parallel
counts partition and "OK\\u2800" a healthy-looking status; invisible-only
and combining-only labels attested as real; NFD/NBSP spellings twinned
plain labels; the receipt reason kept invisible glyphs. The fail-soft
guard must drop/degrade these, never crash at the types boundary and
never attest them.
"""
from __future__ import annotations

import pytest

from core.context_guard import build_context_receipt
from core.types import ContextReceipt, ContextResult, SearchResult

BLANK = "\u2800"
INVISIBLE_SUFFIXES = ["\u2800", "\ue000", "\ufdd0", "\ufffc", "\u3164",
                      "\u115f", "\u034f", "\ufe0f"]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_source_id_invisible_twin_refused(suffix):
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["u1", "u1" + suffix])


@pytest.mark.parametrize("bad", ["\u2800", "\ue000", "\u0301", "cafe\u0301",
                                 "a\u00a0b", "\uff41\uff42\uff43"])
def test_invisible_only_and_twin_labels_refused(bad):
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=[bad])
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=[bad])


def test_counts_and_status_twins_refused():
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={"episodes" + BLANK: 2})
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={BLANK: 1})
    with pytest.raises(ValueError):
        ContextReceipt(status="OK" + BLANK)
    with pytest.raises(ValueError):
        ContextReceipt(requested_mode="\uff41\uff55\uff54\uff4f")


def test_reason_invisible_glyphs_dropped_emoji_kept():
    receipt = ContextReceipt(reason="ok" + BLANK + "\ue000done ❤️")
    assert receipt.reason == "okdone ❤️"
    assert ContextReceipt(reason=BLANK + "\ue000").reason == ""


def test_honest_labels_kept():
    assert ContextReceipt(
        source_ids=["café", "личное", "u-1"]).source_ids == [
            "café", "личное", "u-1"]
    assert SearchResult(
        failed_scopes=["личное", "café"]).failed_scopes == ["личное", "café"]


def test_guard_drops_twins_and_degrades_not_crashes():
    ctx = ContextResult(
        text="hi", token_estimate=5,
        sources={"episodes" + BLANK: 9, "episodes": 3})
    object.__setattr__(ctx, "failed_scopes", ["personal" + BLANK])
    receipt = build_context_receipt(
        query="q", context=ctx, status="OK" + BLANK,
        source_ids=["u1", "u1" + BLANK, BLANK])
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.source_ids == ["u1"]
    assert receipt.source_counts == {"episodes": 3}
    assert "unknown" in receipt.reason
