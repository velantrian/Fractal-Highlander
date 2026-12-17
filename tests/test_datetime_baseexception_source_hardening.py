"""Hostile tzinfo / to_native BaseException at the datetime boundary.

Sync surfaces invoking caller code (tzinfo.utcoffset, getattr/to_native)
let KeyboardInterrupt/SystemExit/GeneratorExit/custom BaseException
escape verbatim with a secret-bearing message, bypassing the honest
None/inf contract (probed 2026-12-17: 20/20 holes). Same conversion as
memory_doctor/derived_graph: no await point, no genuine cancellation
is swallowed. Honest controls must stay exact.
"""
import math
from datetime import date, datetime, timedelta, timezone, tzinfo

import pytest

from core.datetime_utils import (
    calculate_recency_days,
    dt_to_iso,
    normalize_dt,
)

SECRET = "SECRET-MARKER-123"
EXCEPTIONS = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    GeneratorExit(SECRET),
    type("Boom", (BaseException,), {})(SECRET),
]
UTC = timezone.utc


def _evil_dt(exc):
    class EvilTZ(tzinfo):
        def utcoffset(self, dt):
            raise exc

        def dst(self, dt):
            return timedelta(0)

        def tzname(self, dt):
            return "EVIL"

    return datetime(2026, 1, 1, tzinfo=EvilTZ())


@pytest.mark.parametrize("exc", EXCEPTIONS)
def test_hostile_tzinfo_baseexception_is_honest_none(exc):
    dt = _evil_dt(exc)
    assert normalize_dt(dt) is None
    assert dt_to_iso(dt) is None


@pytest.mark.parametrize("exc", EXCEPTIONS)
def test_hostile_tzinfo_recency_is_inf_not_escape(exc):
    dt = _evil_dt(exc)
    assert calculate_recency_days(
        dt, now=datetime(2026, 1, 2, tzinfo=UTC)) == math.inf
    assert calculate_recency_days(
        datetime(2026, 1, 1, tzinfo=UTC), now=dt) == math.inf


@pytest.mark.parametrize("exc", EXCEPTIONS[:2])
def test_to_native_call_baseexception_is_honest_none(exc):
    class W:
        def to_native(self):
            raise exc

    assert normalize_dt(W()) is None


@pytest.mark.parametrize("exc", EXCEPTIONS[:2])
def test_to_native_property_baseexception_is_honest_none(exc):
    class P:
        @property
        def to_native(self):
            raise exc

    assert normalize_dt(P()) is None


def test_honest_controls_stay_exact():
    assert normalize_dt(datetime(2026, 1, 1, 12, tzinfo=UTC)) == datetime(
        2026, 1, 1, 12, tzinfo=UTC)
    assert dt_to_iso(datetime(2026, 1, 1, 12, tzinfo=UTC)) == (
        "2026-01-01T12:00:00+00:00")
    assert calculate_recency_days(
        datetime(2026, 1, 1, tzinfo=UTC),
        now=datetime(2026, 1, 3, tzinfo=UTC)) == 2.0
    assert normalize_dt(datetime(2026, 1, 1, 12)) == datetime(
        2026, 1, 1, 12, tzinfo=UTC)
    assert normalize_dt(date(2026, 1, 1)) == datetime(
        2026, 1, 1, tzinfo=UTC)
    # Honest fixed offset still converts to UTC.
    assert normalize_dt(datetime(
        2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=3)))) == datetime(
        2026, 1, 1, 9, tzinfo=UTC)
