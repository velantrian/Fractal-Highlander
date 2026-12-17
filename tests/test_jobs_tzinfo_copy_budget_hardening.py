"""api/jobs: hostile tzinfo, huge-warning rescan, DAG copy blowup.

2026-12-17 probe HOLES=5/7: _plain_datetime passed tzinfo through
raw, so a hostile tzinfo stored via set_job_timing raised
KeyboardInterrupt(secret) later at isoformat/str/arithmetic on the
read-back job; finish_upload_job rescanned full warning text
(100x200k = 9.3 s under the lock); _safe_copy expanded a shared
DAG [leaf]*50 four deep for 8.3 s on a plain read.
"""
import time
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import api.jobs as J


class _EvilTZ(tzinfo):
    def utcoffset(self, dt):
        raise KeyboardInterrupt("SECRET-tz")

    def dst(self, dt):
        raise KeyboardInterrupt("SECRET-tz")

    def tzname(self, dt):
        raise KeyboardInterrupt("SECRET-tz")


class _FixedTZ(tzinfo):
    def utcoffset(self, dt):
        return timedelta(hours=3)

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "FIXED"


class _FlipTZ(tzinfo):
    def __init__(self):
        self.calls = 0

    def utcoffset(self, dt):
        self.calls += 1
        if self.calls > 1:
            raise KeyboardInterrupt("SECRET-flip")
        return timedelta(hours=1)

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "FLIP"


def _job():
    jid = J.create_upload_job(owner_id="owner1")
    assert jid
    return jid


def test_hostile_tzinfo_refused_not_stored():
    jid = _job()
    assert J.set_job_timing(
        jid, "ingest_started_at",
        datetime(2026, 1, 1, tzinfo=_EvilTZ()), owner_id="owner1") is False
    job = J.get_upload_job(jid, owner_id="owner1")
    assert job["timing"]["ingest_started_at"] is None


def test_foreign_tzinfo_frozen_at_validated_offset():
    jid = _job()
    flip = _FlipTZ()
    assert J.set_job_timing(
        jid, "ingest_started_at",
        datetime(2026, 1, 1, 12, 0, tzinfo=flip), owner_id="owner1") is True
    stored = J.get_upload_job(jid, owner_id="owner1")["timing"][
        "ingest_started_at"]
    assert type(stored.tzinfo) is timezone
    assert stored.utcoffset() == timedelta(hours=1)
    assert "SECRET" not in stored.isoformat()


def test_honest_timezone_and_zoneinfo_preserved():
    jid = _job()
    assert J.set_job_timing(
        jid, "ingest_started_at",
        datetime(2026, 1, 1, 12, 0,
                 tzinfo=timezone(timedelta(hours=2))),
        owner_id="owner1") is True
    stored = J.get_upload_job(jid, owner_id="owner1")["timing"][
        "ingest_started_at"]
    assert stored.utcoffset() == timedelta(hours=2)
    jid2 = _job()
    assert J.set_job_timing(
        jid2, "ingest_started_at",
        datetime(2026, 6, 1, 12, 0, tzinfo=ZoneInfo("Europe/Berlin")),
        owner_id="owner1") is True
    stored2 = J.get_upload_job(jid2, owner_id="owner1")["timing"][
        "ingest_started_at"]
    assert type(stored2.tzinfo) is ZoneInfo
    assert stored2.utcoffset() == timedelta(hours=2)


def test_naive_datetime_stays_naive():
    jid = _job()
    assert J.set_job_timing(
        jid, "ingest_started_at", datetime(2026, 1, 1, 12, 0),
        owner_id="owner1") is True
    stored = J.get_upload_job(jid, owner_id="owner1")["timing"][
        "ingest_started_at"]
    assert stored.tzinfo is None


def test_huge_warnings_finish_fast_and_honest():
    jid = _job()
    t0 = time.time()
    assert J.finish_upload_job(
        jid, {"completeness": "partial",
              "warnings": ["x" * 200_000] * 100},
        owner_id="owner1") is True
    assert time.time() - t0 < 0.5
    job = J.get_upload_job(jid, owner_id="owner1")
    assert job["stage"] == "done_with_warnings"
    assert "warnings_unreadable" not in job["warnings"]


def test_unreadable_warnings_still_flagged():
    jid = _job()
    assert J.finish_upload_job(
        jid, {"completeness": "partial", "warnings": ["ok", 42]},
        owner_id="owner1") is True
    job = J.get_upload_job(jid, owner_id="owner1")
    assert "warnings_unreadable" in job["warnings"]
    jid2 = _job()
    assert J.finish_upload_job(
        jid2, {"completeness": "partial",
               "warnings": ["\u200b" * 5000]},
        owner_id="owner1") is True
    job2 = J.get_upload_job(jid2, owner_id="owner1")
    assert "warnings_unreadable" in job2["warnings"]


def test_safe_copy_shared_dag_bounded_and_isolated():
    leaf = ["x"]
    for _ in range(4):
        leaf = [leaf] * 50
    J._upload_jobs["poisonjob123"] = {
        "owner_id": None, "stage": "pending", "blob": leaf}
    try:
        t0 = time.time()
        out = J.get_upload_job("poisonjob123")
        assert time.time() - t0 < 0.5
        # Mutating the copy must not reach the stored original.
        out["blob"][0][0][0][0][0] = "forged"
        assert leaf[0][0][0][0][0] == "x"
    finally:
        del J._upload_jobs["poisonjob123"]


def test_ascii_control_chars_still_stripped_from_prose():
    jid = _job()
    assert J.update_upload_job(
        jid, owner_id="owner1", stage="ingest",
        error="a\x00b\tc\nd\x7fe") is True
    job = J.get_upload_job(jid, owner_id="owner1")
    assert job["error"] == "abcde"
