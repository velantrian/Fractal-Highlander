"""Residual bare-fromisoformat surfaces attested datetime twin spellings.

The central contract (core/datetime_utils.normalize_dt) refuses
arbitrary date/time separators, overprecise fractions, overflowing
UTC offset components, week dates without a weekday, misplaced
fractions and the RFC 3339 unknown offset "-00:00". The first twin
sweep (test_datetime_twin_surfaces_hardening) routed six surfaces
through it; seven more still parsed with bare datetime.fromisoformat,
so the same stored string attested a moment on one surface and was
refused on another (2026-12-17 probe, 8 twins x 5 surfaces + recall
telemetry's partial regex + the rate-limit labelled-date hint):

- read_receipts._parse_stamp shifted the receipt window by the
  carried offset ("+00:60" -> +01:00);
- context_builder._valid_at_is_current attested a current fact;
- search_strategies._parse_moment attested the shifted moment;
- dedupe._master_sort_key let a twin spelling win master selection;
- jobs.cleanup_old_jobs deleted a job on an unprovable start stamp;
- recall_telemetry returned twin stamps verbatim (its regex caught
  only colon-form "-00:00"/"+00:60");
- rate_limit_retry's labelled-date hint attested a retry moment up
  to an hour early on an overflowing/unknown offset.

Every surface now goes through normalize_dt, keeping its own honest
semantics (receipts still require an explicit offset; naive/bare
dates still mean UTC where they did; an unprovable job stamp keeps
the job; a refused retry hint waits instead of hammering).
"""
import asyncio
import math
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

import api.jobs as jobs
from core.rate_limit_retry import _provider_hint_seconds
from core.read_receipts import _parse_stamp
from core.recall_telemetry import read_recall_signals
from queries.context_builder import _valid_at_is_current
from queries.dedupe import _master_sort_key
from queries.search_strategies import _parse_moment

TWINS = [
    "2020-12-16X12:00:00+00:00",           # arbitrary separator
    "2020-12-16T12:00:00.1234567+00:00",   # overprecise, truncated
    "2020-12-16T12:00:00+00:60",           # offset overflow carried
    "2020-12-16T12:00:00+00:00:99",        # offset seconds overflow
    "2020-W51T12:00:00+00:00",             # week without weekday
    "2020-12-16T12,5+00:00",               # fraction not on seconds
    "2020-12-16T12:00:00-00:00",           # unknown local offset
    "2020-12-16T12:00:00+00:00:00.5",      # fraction in the offset
]
HONEST = "2020-12-16T12:00:00+00:00"
NOON = datetime(2020, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", TWINS)
def test_receipt_stamp_refuses_twins(value):
    assert _parse_stamp(value) is None


def test_receipt_stamp_honest_semantics_kept():
    assert _parse_stamp(HONEST) == NOON
    assert _parse_stamp("2020-12-16T12:00:00+01:00") == datetime(
        2020, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert _parse_stamp("2020-12-16T12:00:00Z") == NOON
    assert _parse_stamp("2020-12-16T12:00:00-00:01") == datetime(
        2020, 12, 16, 12, 1, tzinfo=timezone.utc)
    # Still strict: naive and bare dates carry no zone to attest.
    assert _parse_stamp("2020-12-16T12:00:00") is None
    assert _parse_stamp("2020-12-16") is None
    assert _parse_stamp(NOON) == NOON
    assert _parse_stamp(datetime(2020, 12, 16, 12, 0)) is None


def test_receipt_stamp_unknown_offset_tzinfo_refused():
    class UnknownTz(tzinfo):
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

    # astimezone() read an unknown offset as local time before.
    stamp = datetime(2020, 12, 16, 12, 0, tzinfo=UnknownTz())
    assert _parse_stamp(stamp) is None


@pytest.mark.parametrize("value", TWINS)
def test_valid_at_current_refuses_twins(value):
    assert _valid_at_is_current(value) is False


def test_valid_at_current_honest_kept():
    assert _valid_at_is_current(HONEST) is True
    assert _valid_at_is_current("2020-12-16T12:00:00") is True
    assert _valid_at_is_current("2020-12-16") is True
    assert _valid_at_is_current(None) is True
    assert _valid_at_is_current("2999-01-01T00:00:00+00:00") is False


@pytest.mark.parametrize("value", TWINS)
def test_search_parse_moment_refuses_twins(value):
    assert _parse_moment(value) is None


def test_search_parse_moment_honest_kept():
    assert _parse_moment(HONEST) == NOON
    assert _parse_moment("2020-12-16T12:00:00+01:00") == datetime(
        2020, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert _parse_moment("2020-12-16T12:00:00") == NOON
    assert _parse_moment("2020-12-16") == datetime(
        2020, 12, 16, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", TWINS)
def test_dedupe_master_key_twin_sorts_unknown(value):
    key = _master_sort_key({"uuid": "a", "created_at": value})
    assert key[0] == "\uffff"


def test_dedupe_master_key_honest_kept():
    assert _master_sort_key({"uuid": "a", "created_at": HONEST}) == (
        "2020-12-16T12:00:00+00:00", "a")
    assert _master_sort_key(
        {"uuid": "a", "created_at": "2020-12-16T12:00:00+01:00"}) == (
        "2020-12-16T11:00:00+00:00", "a")


@pytest.mark.parametrize("value", TWINS)
def test_jobs_cleanup_twin_stamp_keeps_job(value):
    jobs._upload_jobs.clear()
    jobs._upload_jobs["job1"] = {"started_at": value, "owner_id": None}
    try:
        assert jobs.cleanup_old_jobs(24) == 0
        assert "job1" in jobs._upload_jobs
    finally:
        jobs._upload_jobs.clear()


def test_jobs_cleanup_honest_old_job_removed():
    jobs._upload_jobs.clear()
    jobs._upload_jobs["job1"] = {"started_at": HONEST, "owner_id": None}
    try:
        assert jobs.cleanup_old_jobs(24) == 1
        assert jobs._upload_jobs == {}
    finally:
        jobs._upload_jobs.clear()


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **kwargs):
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


def _recall(stamp):
    return asyncio.run(read_recall_signals(
        _Graphiti([{
            "recall_count": 1, "unique_queries": 1,
            "first_recalled_at": stamp,
            "last_recalled_at": "2020-12-17T00:00:00+00:00",
        }]), user_id="velan", object_uuid="obj-1"))


@pytest.mark.parametrize("value", TWINS + [
    "2020-12-16T12:00:00-0000",   # basic-format unknown offset
    "2020-12-16T12:00:00+0060",   # basic-format offset overflow
    " 2020-12-16T12:00:00+00:00 ",
])
def test_recall_stamp_refuses_twins(value):
    assert _recall(value)["first_recalled_at"] is None


def test_recall_stamp_honest_verbatim_kept():
    assert _recall(HONEST)["first_recalled_at"] == HONEST
    assert _recall("2020-12-16")["first_recalled_at"] == "2020-12-16"
    assert _recall(
        "2020-12-16T12:00:00")["first_recalled_at"] == \
        "2020-12-16T12:00:00"


@pytest.mark.parametrize("stamp", [
    "2999-12-16T12:00:00+00:60",
    "2999-12-16T12:00:00-00:00",
])
def test_rate_limit_labelled_date_twin_waits(stamp):
    hint = _provider_hint_seconds(RuntimeError(f"retry_at: {stamp}"))
    assert hint == math.inf


def test_rate_limit_labelled_date_honest_kept():
    hint = _provider_hint_seconds(
        RuntimeError("retry_at: 2999-12-16T12:00:00+00:00"))
    assert hint is not None and math.isfinite(hint) and hint > 0
    past = _provider_hint_seconds(
        RuntimeError("retry_at: 2020-01-01T00:00:00Z"))
    assert past == 0.0
