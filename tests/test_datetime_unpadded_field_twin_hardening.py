"""Unpadded-field / multi-space datetime twins must not attest a moment.

The strptime format loop was lenient where fromisoformat is strict:
% m/%d/%H/%M/%S accept single digits and a space in the format matches
any run of whitespace, so "2023-1-1T1:1:1" and "2023-12-01  12:00:00"
attested a clean moment under a twin spelling -- while the bare date
"2023-1-1" was honestly refused.  Same inconsistency class as the
non-ASCII digits and non-ISO separators already refused: one moment,
one spelling family (ISO 8601 padded fields, single separator).
"""

from datetime import datetime, timezone

import pytest

from core.datetime_utils import normalize_dt

UNPADDED = [
    "2023-1-01T12:00:00",
    "2023-12-1T12:00:00",
    "2023-1-1T12:00:00",
    "2023-12-01T1:00:00",
    "2023-12-01T12:0:00",
    "2023-12-01T12:00:0",
    "2023-1-1T1:1:1",
    "2023-12-01 1:00:00",
    "2023-12-01 12:0:00",
    "2023-12-01T1:00:00+00:00",
    "2023-12-01T12:00:00.123456+00:00".replace("12:00:00", "1:00:00"),
]

MULTI_SPACE = [
    "2023-12-01  12:00:00",
    "2023-12-01   12:00:00",
    "2023-12-01  12:00:00+00:00",
    "2023-12-01  12:00:00.123456",
]


@pytest.mark.parametrize("value", UNPADDED + MULTI_SPACE)
def test_unpadded_or_multi_space_twin_refused(value):
    assert normalize_dt(value) is None


HONEST = {
    "2023-12-01T12:00:00": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    "2023-12-01 12:00:00": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    "2023-12-01T12:00:00.123456+00:00": datetime(
        2023, 12, 1, 12, 0, 0, 123456, tzinfo=timezone.utc),
    "2023-12-01 12:00:00+03:00": datetime(2023, 12, 1, 9, tzinfo=timezone.utc),
    "2023-12-01T12:00:00Z": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    "2023-12-01t12:00:00z": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    "2023-12-01": datetime(2023, 12, 1, tzinfo=timezone.utc),
    "20231201T120000": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    "2023-W48-5": datetime(2023, 12, 1, tzinfo=timezone.utc),
    "2023-12-01T12:00:00,5": datetime(
        2023, 12, 1, 12, 0, 0, 500000, tzinfo=timezone.utc),
    "2023-12-01T12:00": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
    " 2023-12-01T12:00:00 ": datetime(2023, 12, 1, 12, tzinfo=timezone.utc),
}


@pytest.mark.parametrize("value,expected", HONEST.items())
def test_honest_iso_spellings_still_attest(value, expected):
    assert normalize_dt(value) == expected
