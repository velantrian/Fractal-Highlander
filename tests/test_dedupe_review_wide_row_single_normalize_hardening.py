"""Dedupe review scan must stay bounded in width, not only in rows.

Probed 2026-12-16: MAX_ROWS bounded the row count, but a row carrying
50k keys was rescanned linearly for every field (uuid/group_id/text),
so 200 such rows cost ~1.5s of pure key scanning; and every episode
body was normalized twice — once for the visible-base check and again
inside fingerprint() — so 2000 rows with 10k bodies cost ~8.1s.
Rows wider than any real episode/entity record are now excluded with
an honest reason (same 128-key cap as read_receipts), and the body is
normalized once, with the digest taken over that single normalization
(byte-identical to fingerprint(body)).
"""
import time

import core.dedupe_review as dedupe
import core.text_utils as text_utils
from core.dedupe_review import entity_candidate_report, episode_candidate_report
from core.text_utils import fingerprint


def _wide_episode(uid, extra_keys):
    row = {f"k{i}": i for i in range(extra_keys)}
    row.update(uuid=uid, group_id="personal", text="hello world")
    return row


def _wide_entity(uid, extra_keys):
    row = {f"k{i}": i for i in range(extra_keys)}
    row.update(uuid=uid, group_id="personal", normalized_name="alice")
    return row


def test_wide_episode_row_is_excluded_not_scanned():
    report = episode_candidate_report(
        [_wide_episode("u1", 5000), _wide_episode("u2", 5000)])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2
    assert {e["reason"] for e in report["excluded"]} == {"ROW_TOO_WIDE"}


def test_wide_entity_row_is_excluded_not_scanned():
    report = entity_candidate_report(
        [_wide_entity("u1", 5000), _wide_entity("u2", 5000)])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2
    assert {e["reason"] for e in report["excluded"]} == {"ROW_TOO_WIDE"}


def test_honest_wide_enough_row_still_speaks():
    # 125 extra + 3 real fields = exactly the 128-key cap: still valid.
    report = episode_candidate_report(
        [_wide_episode("u1", 125), _wide_episode("u2", 125)])
    assert report["candidate_total"] == 1
    assert report["excluded_total"] == 0


def test_episode_body_normalized_once(monkeypatch):
    calls = []
    real_dedupe = dedupe.normalize_text
    real_utils = text_utils.normalize_text

    def counting_dedupe(text):
        calls.append(text)
        return real_dedupe(text)

    def counting_utils(text):
        calls.append(text)
        return real_utils(text)

    monkeypatch.setattr(dedupe, "normalize_text", counting_dedupe)
    monkeypatch.setattr(text_utils, "normalize_text", counting_utils)
    rows = [{"uuid": f"u{i}", "group_id": "personal",
             "text": f"body number {i}"} for i in range(10)]
    episode_candidate_report(rows)
    assert len(calls) == 10


def test_digest_still_equals_fingerprint_of_body():
    body = "  Ёлка   Ｖelan\u200b memory  "
    rows = [{"uuid": "u1", "group_id": "personal", "text": body},
            {"uuid": "u2", "group_id": "personal", "text": body}]
    report = episode_candidate_report(rows)
    assert report["candidate_total"] == 1
    assert report["candidate_groups"][0]["body_fingerprint"] == fingerprint(
        body.strip())


def test_large_bodies_have_speed_margin():
    rows = [{"uuid": f"u{i}", "group_id": "personal",
             "text": "x " * 5000 + str(i)} for i in range(500)]
    started = time.perf_counter()
    episode_candidate_report(rows)
    elapsed = time.perf_counter() - started
    # Double normalization measured ~2.0s for this shape; single pass
    # must keep a wide margin under that even on a loaded box.
    assert elapsed < 1.6, elapsed
