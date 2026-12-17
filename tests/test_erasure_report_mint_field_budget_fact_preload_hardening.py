"""ErasureReport mint, _field_carries budget, fact preload caps.

Probe 2026-12-16 (Страж): _field_carries re-normalised and re-split
the field inside the token x variant loop (200k field x 1000 tokens
~minutes, erase_fact never finished), a direct ErasureReport(...)
constructor attested a fake clean report (target/carrier sitting in
remaining beside leak_after=(), empty report) and post-hoc
object.__setattr__ tampering was undetectable, and FactStore loaded
a tampered 50MB text/audience row into Python whole before the caps
refused it (peak 47-95MB).
"""
import dataclasses
import json
import sqlite3
import time
import tracemalloc

import pytest

from core.erasure_recovery import (ErasureReport, Trace, _field_carries,
                                   erase_fact)
from core.fact_store import FactStore


# --- 1. _field_carries: hoisted normalisation + phrase budget --------

def test_field_carries_200k_by_1000_tokens_fast():
    field = "слово " * 33_333  # ~200k chars
    tokens = tuple(f"токен{i}" for i in range(1_000))
    start = time.monotonic()
    assert _field_carries(field, tokens) is False
    assert time.monotonic() - start < 5.0


def test_field_carries_still_finds_matches():
    # Plain substring, in-word.
    assert _field_carries("про prefixbordo всё", ("bordo",)) is True
    # Phrase across punctuation, inflected last word.
    assert _field_carries("клиника, бордо! открыта",
                          ("клиника бордо",)) is True
    assert _field_carries("клиника бордоская открыта",
                          ("клиника бордо",)) is True
    # Confusable: Latin p inside Cyrillic word matches Cyrillic token.
    assert _field_carries("про Боpдо всё", ("бордо",)) is True
    # Fullwidth folds through NFKC.
    assert _field_carries("про ＢＯＲＤＯ всё", ("бордо",)) is True
    # No match stays no match.
    assert _field_carries("про чай и кофе", ("бордо", "клиника бордо")) \
        is False


def test_field_carries_phrase_budget_fail_closed_and_small_exact():
    # Small legitimate input: budget must not fire, answer exact.
    field = "слово " * 5_000
    tokens = tuple(f"фраза{i} вторая" for i in range(100))
    assert _field_carries(field, tokens) is False
    # Huge field x many phrase tokens: past the work budget the scan
    # holds (True = over-deletion), never waves through unscanned,
    # and returns promptly instead of scanning every window.
    big = "слово " * 33_333
    many = tuple(f"фраза{i} вторая" for i in range(1_000))
    start = time.monotonic()
    assert _field_carries(big, many) is True
    assert time.monotonic() - start < 5.0


def test_erase_fact_big_field_many_tokens_completes():
    traces = [Trace("fact-1", "text", "слово " * 33_333),
              Trace("tea", "text", "чай", honest_neighbor=True)]
    tokens = tuple(f"токен{i}" for i in range(1_000))
    start = time.monotonic()
    report = erase_fact(traces, "fact-1", distinctive_tokens=tokens)
    assert time.monotonic() - start < 10.0
    assert [t.trace_id for t in report.remaining] == ["tea"]
    assert report.leak_after == ()


# --- 2. ErasureReport: only erase_fact mints -------------------------

@pytest.mark.parametrize("make", [
    # Empty fake-clean report.
    lambda: ErasureReport((), (), (), 0, 0),
    # Target sitting in remaining beside leak_after=().
    lambda: ErasureReport((), (Trace("fact-1", "text", "секрет"),),
                          (), 0, 0),
    # Token carrier in remaining, leak claimed empty.
    lambda: ErasureReport(("fact-1",),
                          (Trace("note", "text", "про бордо"),), (), 0, 0),
    # Plausible honest-looking shape, still not minted.
    lambda: ErasureReport(("fact-1",),
                          (Trace("tea", "text", "чай",
                                 honest_neighbor=True),), (), 1, 0),
])
def test_direct_erasure_report_refused(make):
    with pytest.raises(ValueError):
        make()


def test_minted_report_validates_and_tamper_detected():
    traces = [Trace("fact-1", "text", "секрет про Бордо"),
              Trace("tea", "text", "чай", honest_neighbor=True)]
    report = erase_fact(traces, "fact-1", distinctive_tokens=("бордо",))
    report._validate()  # honest mint passes
    assert report.price == 0.0
    # dataclasses.replace swaps content under the copied attestation.
    with pytest.raises(ValueError):
        dataclasses.replace(report, leak_after=("tea",))
    with pytest.raises(ValueError):
        dataclasses.replace(report, remaining=())
    # Post-hoc tampering is caught by _validate, field by field.
    for name, value in [("leak_after", ("tea",)),
                        ("remaining", ()),
                        ("removed_ids", ()),
                        ("honest_total", 5),
                        ("honest_removed", 1)]:
        object.__setattr__(report, name, value)
        with pytest.raises(ValueError):
            report._validate()
        # restore via a fresh mint for the next field
        report = erase_fact(traces, "fact-1",
                            distinctive_tokens=("бордо",))


# --- 3. FactStore: caps enforced in SQL, before loading --------------

def _tamper(path, sql, params):
    conn = sqlite3.connect(path)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


def test_records_bloated_text_refused_without_loading(tmp_path):
    path = str(tmp_path / "facts.db")
    with FactStore(path) as store:
        store.write_fact("owner", "секрет", fact_id="f1")
        _tamper(path, "UPDATE facts SET text=?", ("x" * 25_000_000,))
        tracemalloc.start()
        try:
            with pytest.raises(ValueError):
                store.records("owner")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # The 25MB value never entered Python (old peak ~47MB+).
        assert peak < 5_000_000


def test_records_bloated_audience_and_fact_id_refused(tmp_path):
    path = str(tmp_path / "facts.db")
    with FactStore(path) as store:
        store.write_fact("owner", "секрет", fact_id="f1",
                         allowed_recipients=("wife",))
        # Valid JSON, merely padded past the preload cap: the old code
        # parsed it whole and happily returned the record.
        bloated = json.dumps(["wife"]) + " " * 3_000_000
        _tamper(path, "UPDATE facts SET allowed_recipients=?", (bloated,))
        with pytest.raises(ValueError):
            store.records("owner")
        _tamper(path, "UPDATE facts SET allowed_recipients='[\"wife\"]',"
                      " fact_id=?", ("f" * 257,))
        with pytest.raises(ValueError):
            store.records("owner")


def test_records_legitimate_boundary_sizes_still_read(tmp_path):
    path = str(tmp_path / "facts.db")
    with FactStore(path) as store:
        # Text exactly at the MemoryFact cap.
        store.write_fact("owner", "я" * 200_000, fact_id="f" * 256,
                         allowed_recipients=("wife",))
        # Audience JSON exactly at the preload cap (whitespace pad).
        padded = json.dumps(["wife"])
        padded += " " * (2_000_000 - len(padded))
        _tamper(path, "UPDATE facts SET allowed_recipients=?", (padded,))
        records = store.records("owner")
        assert len(records) == 1
        assert records[0].allowed_recipients == ("wife",)
        # One char past the cap refuses.
        _tamper(path, "UPDATE facts SET allowed_recipients=?",
                (padded + " ",))
        with pytest.raises(ValueError):
            store.records("owner")


def test_grant_on_bloated_json_refused_store_stays_readable(tmp_path):
    path = str(tmp_path / "facts.db")
    with FactStore(path) as store:
        store.write_fact("owner", "секрет", fact_id="f1",
                         allowed_recipients=("wife",))
        store.write_fact("other", "чужой", fact_id="g1")
        bloated = json.dumps(["wife"]) + " " * 3_000_000
        _tamper(path, "UPDATE facts SET observed_by=? WHERE fact_id='f1'",
                (bloated,))
        with pytest.raises(ValueError):
            store.grant_recipient("owner", "f1", "agent")
        # Not bricked: other owner reads, and once the row is repaired
        # the same store grants and reads normally (no stuck txn).
        assert len(store.records("other")) == 1
        _tamper(path, "UPDATE facts SET observed_by='[]' "
                      "WHERE fact_id='f1'", ())
        assert store.grant_recipient("owner", "f1", "agent") is True
        records = store.records("owner")
        assert records[0].allowed_recipients == ("wife", "agent")
