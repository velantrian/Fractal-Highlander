"""Basic week dates (2023W527) were missing from the separator guard:
any character separated date and time (X, _, / attested a twin spelling),
while the honest trailing Z was refused as if on a bare date. A week
without a weekday (2023W52 / 2023-W52) attested Monday, inventing the
day; the sibling reduced form 2023-12 is already refused."""
import pytest

from core.datetime_utils import normalize_dt


@pytest.mark.parametrize("value", [
    # garbage separators on a basic week date
    "2023W527X12:00",
    "2023W527x12:00",
    "2023W527_12:00",
    "2023W527/12:00",
    "2023W527|12:00",
    "2023W527X120000",
    # week without a weekday invents Monday
    "2023W52",
    "2023-W52",
    "2023W52T12:00",
    "2023-W52T12:00",
    "2023W52 12:00",
    "2023-W52 12:00",
    "2023W52X12:00",
    # Z on a bare basic week date still invents time and zone
    "2023W527Z",
    "2023W527z",
])
def test_basic_week_garbage_refused(value):
    assert normalize_dt(value) is None


@pytest.mark.parametrize("value,expected", [
    ("2023W527T12:00", "2023-12-31T12:00:00+00:00"),
    ("2023W527T12:00Z", "2023-12-31T12:00:00+00:00"),
    ("2023W527t12:00z", "2023-12-31T12:00:00+00:00"),
    ("2023W527 12:00", "2023-12-31T12:00:00+00:00"),
    ("2023W527T120000+00:00", "2023-12-31T12:00:00+00:00"),
    ("2023W527", "2023-12-31T00:00:00+00:00"),
    ("2023-W52-7T12:00Z", "2023-12-31T12:00:00+00:00"),
    ("2020W537T12:00", "2021-01-03T12:00:00+00:00"),
])
def test_basic_week_honest_spellings_attest(value, expected):
    result = normalize_dt(value)
    assert result is not None
    assert result.isoformat() == expected
