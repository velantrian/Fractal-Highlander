"""fromisoformat accepts any char as date/time separator and strip()
eats control whitespace: garbage spellings attested clean moments."""
import pytest

from core.datetime_utils import normalize_dt


@pytest.mark.parametrize("value", [
    "2023-12-01X12:00:00",
    "2023-12-01x12:00:00",
    "2023-12-01_12:00:00",
    "2023-12-01/12:00:00",
    "2023-12-01|12:00:00",
    "20231201X120000",
    "2023-W48-5X12:00:00",
    "2023-12-01\t12:00:00",
    "2023-12-01\x0012:00:00",
    "2023-12-01\x7f12:00:00",
    "2023-12-01T12:00:00\x00",
    "2023-12-01T12:00:00+00:00\x1f",
    "\n2023-12-01",
    "2023-12-01\n",
    "\x0b2023-12-01T12:00:00",
    "2023-12-01Z",
    "2023-12-01z",
    "20231201Z",
    "2023-W48-5Z",
])
def test_garbage_spellings_refused(value):
    assert normalize_dt(value) is None


@pytest.mark.parametrize("value,expected", [
    ("2023-12-01T12:00:00+00:00", "2023-12-01T12:00:00+00:00"),
    ("2023-12-01t12:00:00Z", "2023-12-01T12:00:00+00:00"),
    ("2023-12-01 12:00:00", "2023-12-01T12:00:00+00:00"),
    ("20231201T120000", "2023-12-01T12:00:00+00:00"),
    ("2023-W48-5", "2023-12-01T00:00:00+00:00"),
    ("2023-12-01", "2023-12-01T00:00:00+00:00"),
    (" 2023-12-01 ", "2023-12-01T00:00:00+00:00"),
    ("2023-12-01T12:00:00,5", "2023-12-01T12:00:00.500000+00:00"),
    ("2023-12-01T12:00:00+00:00:30", "2023-12-01T11:59:30+00:00"),
])
def test_honest_spellings_kept(value, expected):
    result = normalize_dt(value)
    assert result is not None and result.isoformat() == expected
