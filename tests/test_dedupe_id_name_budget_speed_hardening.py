"""Dedupe id/name scan bound (probed 2026-12-16, Strazh probe).

Per-row caps alone allowed 100k rows x 2 ids x 512 chars through
~13 Python per-char passes in _clean_id: ASCII id-512 ~77s/100k
rows, Cyrillic ~200s, entity names (no total budget at all)
~134-189s, all attesting a complete scan.  ASCII ids now take an
exactly-equivalent regex fast path, the non-ASCII checks are one
merged pass with a cached NFKC-twin test (fuzz vs the old _clean_id:
0 diffs on 40k strings), and non-ASCII id/name chars are charged
to a total budget whose crossing attests truncated.
"""
import time

from core.dedupe_review import (
    MAX_TOTAL_NONASCII_ID_NAME_CHARS,
    _clean_id,
    entity_candidate_report,
    episode_candidate_report,
)


def test_ascii_id_fast_path_semantics():
    assert _clean_id("chat:0123abcd") == "chat:0123abcd"
    assert _clean_id("a|b-c_d.e'f") == "a|b-c_d.e'f"
    assert _clean_id("a" * 512) == "a" * 512
    assert _clean_id("...") is None          # no visible base
    assert _clean_id("a b") is None          # internal whitespace
    assert _clean_id("a/b") is None
    assert _clean_id("a\\b") is None
    assert _clean_id("a[b]") is None
    assert _clean_id("a\x00b") is None
    assert _clean_id("a\x7fb") is None
    assert _clean_id("") is None


def test_nonascii_id_semantics_unchanged():
    assert _clean_id("группа-1") == "группа-1"
    assert _clean_id("pers\u043enal") is None   # mixed-script twin
    assert _clean_id("группа\u2010x") is None   # separator lookalike
    assert _clean_id("группа\uff1ax") is None   # NFKC colon twin
    assert _clean_id("группа\u200bx") is None   # zero-width
    assert _clean_id("...ж") == "...ж"


def test_ascii_long_ids_scan_bounded():
    rows = [{"uuid": "a" * 512, "group_id": "b" * 512,
             "text": "hello world"} for _ in range(20000)]
    start = time.time()
    report = episode_candidate_report(rows)
    assert time.time() - start < 5.0
    assert report["rows_scanned"] == 20000
    assert report["truncated"] is False


def test_nonascii_id_budget_truncates_honestly():
    per_row = 1024
    rows = [{"uuid": "ж" * 512, "group_id": "я" * 512,
             "text": "hello world"}
            for _ in range(MAX_TOTAL_NONASCII_ID_NAME_CHARS // per_row + 50)]
    report = episode_candidate_report(rows)
    assert report["truncated"] is True
    assert report["rows_scanned"] == \
        MAX_TOTAL_NONASCII_ID_NAME_CHARS // per_row


def test_entity_name_budget_truncates_honestly():
    rows = [{"uuid": f"u{i}", "group_id": "g",
             "normalized_name": "ж" * 512}
            for i in range(MAX_TOTAL_NONASCII_ID_NAME_CHARS // 512 + 50)]
    report = entity_candidate_report(rows)
    assert report["truncated"] is True
    assert report["rows_scanned"] == \
        MAX_TOTAL_NONASCII_ID_NAME_CHARS // 512


def test_legit_cyrillic_groups_not_truncated():
    rows = [{"uuid": f"u{i}", "group_id": "группа-личная",
             "text": f"body {i}"} for i in range(2000)]
    report = episode_candidate_report(rows)
    assert report["rows_scanned"] == 2000
    assert report["truncated"] is False
