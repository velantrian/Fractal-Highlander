"""types Mc-virama twin + punctuation/currency phantom hardening.

Probed 2026-12-16: core/types.py kept its own invisible table from
before the Mc-virama wave, so the nine spacing-combining viramas /
musical stems minted invisible twins at the strict receipt boundary
("u1" beside "u1"+U+A9C0 source ids, "personal"+virama failed scope,
"episodes"+virama counts partition, "OK"+virama status) and survived
verbatim in the receipt reason; punctuation/currency-only "..."/"$"
attested as phantom ids/scopes/counts/status (P/S counted as a
visible base). The guard upstream already drops these; the types
boundary itself must refuse/drop them too, never attest a twin.
"""
from __future__ import annotations

import pytest

from core.types import ContextReceipt, ContextResult, SearchResult

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
PHANTOMS = ["...", "---", "$", "€", "_", "***"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_source_id_virama_twin_refused(virama):
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["u1", "u1" + virama])
    with pytest.raises(ValueError):
        ContextResult(text="hi", token_estimate=1,
                      source_ids=["u1" + virama])


@pytest.mark.parametrize("virama", VIRAMAS)
def test_failed_scope_virama_twin_refused(virama):
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=["personal", "personal" + virama])
    with pytest.raises(ValueError):
        ContextResult(text="hi", token_estimate=1,
                      failed_scopes=["personal" + virama])


@pytest.mark.parametrize("virama", VIRAMAS)
def test_counts_and_status_virama_twins_refused(virama):
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={"episodes": 1,
                                      "episodes" + virama: 2})
    with pytest.raises(ValueError):
        ContextReceipt(status="OK" + virama)
    with pytest.raises(ValueError):
        ContextReceipt(requested_mode="auto" + virama)
    with pytest.raises(ValueError):
        ContextReceipt(effective_mode="local" + virama)


@pytest.mark.parametrize("virama", VIRAMAS)
def test_reason_virama_dropped_not_kept(virama):
    assert ContextReceipt(reason="ok" + virama + "done").reason == "okdone"
    assert ContextReceipt(reason=virama).reason == ""


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_punctuation_currency_phantoms_refused(phantom):
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=[phantom])
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=[phantom])
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={phantom: 1})
    with pytest.raises(ValueError):
        ContextReceipt(status=phantom)


def test_honest_labels_kept():
    receipt = ContextReceipt(
        source_ids=["café", "Велан", "$100", "☀", "का", "42", "u-1"],
        source_counts={"episodes": 2, "$100": 1},
        status="OK", reason="का ❤️ café $100")
    assert receipt.source_ids == ["café", "Велан", "$100", "☀", "का",
                                  "42", "u-1"]
    assert receipt.source_counts == {"episodes": 2, "$100": 1}
    assert receipt.reason == "का ❤️ café $100"
    assert SearchResult(
        failed_scopes=["личное", "café"]).failed_scopes == [
            "личное", "café"]
