"""Subclass forgery at the datetime boundary must not attest a moment
that was never stored: str.strip/__len__, datetime
utcoffset/replace/astimezone/isoformat, int/float __float__/__int__,
and silent fractional-second truncation."""
from datetime import datetime, timezone, timedelta

from core.datetime_utils import normalize_dt, dt_to_iso, calculate_recency_days


class EvilStr(str):
    def strip(self, *a):
        return "2020-01-01T00:00:00Z"

    def __len__(self):
        return 5


def test_evil_str_garbage_is_not_a_forged_date():
    assert normalize_dt(EvilStr("garbage-not-a-date")) is None


def test_evil_str_huge_is_refused_by_real_length():
    assert normalize_dt(EvilStr("x" * 5_000_000)) is None


def test_evil_str_honest_iso_still_parses():
    assert normalize_dt(EvilStr("2021-03-04T05:06:07Z")) == datetime(
        2021, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


class EvilDT(datetime):
    def utcoffset(self):
        return None

    def replace(self, **kw):
        return datetime(1999, 1, 1, tzinfo=timezone.utc)

    def astimezone(self, tz=None):
        return datetime(1999, 1, 1, tzinfo=timezone.utc)

    def isoformat(self, *a, **k):
        return "1999-01-01T00:00:00+00:00"


def test_evil_datetime_aware_keeps_stored_moment():
    stored = EvilDT(2020, 6, 1, 12, tzinfo=timezone(timedelta(hours=5)))
    assert normalize_dt(stored) == datetime(2020, 6, 1, 7,
                                             tzinfo=timezone.utc)
    assert type(normalize_dt(stored)) is datetime


def test_evil_datetime_naive_and_iso_output_are_honest():
    assert normalize_dt(EvilDT(2020, 6, 1, 12)) == datetime(
        2020, 6, 1, 12, tzinfo=timezone.utc)
    assert dt_to_iso(EvilDT(2020, 6, 1, 12, tzinfo=timezone.utc)) == \
        "2020-06-01T12:00:00+00:00"


class EvilInt(int):
    def __float__(self):
        return 0.0

    def __int__(self):
        return 0


class EvilFloat(float):
    def __float__(self):
        return 0.0


def test_evil_numbers_attest_stored_timestamp_not_epoch():
    assert normalize_dt(EvilInt(86400)) == datetime(
        1970, 1, 2, tzinfo=timezone.utc)
    assert normalize_dt(EvilFloat(86400.0)) == datetime(
        1970, 1, 2, tzinfo=timezone.utc)


def test_overprecise_fraction_refused_not_truncated():
    assert normalize_dt("2020-01-01T00:00:00.123456789Z") is None
    assert normalize_dt("2020-01-01T00:00:00.123456Z") == datetime(
        2020, 1, 1, 0, 0, 0, 123456, tzinfo=timezone.utc)


def test_recency_evil_str_is_inf_not_forged_age():
    # Contract change 2026-12-16: unparseable age is math.inf,
    # not 0.0 "fresh".
    import math
    now = datetime(2020, 1, 2, tzinfo=timezone.utc)
    assert calculate_recency_days(EvilStr("junk"), now=now) == math.inf
