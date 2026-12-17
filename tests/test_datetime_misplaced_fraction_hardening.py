"""Fraction after hour/minute (time or offset) must not attest a
silently rewritten moment: fromisoformat reads "12,5" as 12:00:00.5
(not 12:30), "12:00,5" as +0.5s (not +30s), and drops "+00:00,5" /
"+00:00:00,5" fractions entirely. Only a fraction attached to
the time's own seconds is honest (dot/comma alike); any offset
fraction is dropped by fromisoformat and refused.
"""
from datetime import datetime, timezone

import pytest

from core.datetime_utils import normalize_dt

MISPLACED = [
    "2023-12-01T12.5",
    "2023-12-01T12,5",
    "2023-12-01T12,5Z",
    "2023-12-01 12.5",
    "20231201T12.5",
    "2023-12-01T12:00.5",
    "2023-12-01T12:00,5",
    "20231201T1200.5",
    "2023-12-01T12:00:00+00.5",
    "2023-12-01T12:00:00+00,5",
    "2023-12-01T12:00:00+00:00.5",
    "2023-12-01T12:00:00+00:00,5",
    "2023-12-01T12:00:00+0000.5",
    "2023-12-01T12:00:00+00:00:00,5",
    "2023-12-01T12:00:00+000000,5",
    "2023-12-01T12:00:00-05:00:00,5",
    "2023-12-01T12:00:00+00:00:00.5",
    "2023-12-01T12:00:00+000000.5",
    "2023-12-01T12:00:00.5+00:00:00.5",
]

HONEST = [
    ("2023-12-01T12:00:00.5", datetime(2023, 12, 1, 12, 0, 0, 500000,
                                        tzinfo=timezone.utc)),
    ("2023-12-01T12:00:00,5", datetime(2023, 12, 1, 12, 0, 0, 500000,
                                        tzinfo=timezone.utc)),
    ("20231201T120000.5", datetime(2023, 12, 1, 12, 0, 0, 500000,
                                    tzinfo=timezone.utc)),
    ("2023-12-01T12:00:00", datetime(2023, 12, 1, 12, 0, 0,
                                      tzinfo=timezone.utc)),
    ("2023-12-01", datetime(2023, 12, 1, tzinfo=timezone.utc)),
]


@pytest.mark.parametrize("value", MISPLACED)
def test_misplaced_fraction_refused(value):
    assert normalize_dt(value) is None


@pytest.mark.parametrize("value,expected", HONEST)
def test_seconds_fraction_still_honest(value, expected):
    assert normalize_dt(value) == expected
