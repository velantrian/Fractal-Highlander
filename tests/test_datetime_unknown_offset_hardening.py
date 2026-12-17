"""RFC 3339 section 4.3: "-00:00" means the local offset is unknown,
not UTC. fromisoformat silently attested it as +00:00, inventing the
zone (and shifting the moment by up to a day) on both attestation
surfaces: normalize_dt and verifier.parse_utc. An unknown offset must
give an honest None; a real negative offset ("-00:01", "-01:00") and
the honest UTC spellings ("+00:00", "Z") keep attesting."""
import pytest

from core.datetime_utils import normalize_dt
from core.verifier import parse_utc


@pytest.mark.parametrize("value", [
    "2023-12-01T12:00:00-00:00",
    "2023-12-01T12:00:00-00",
    "2023-12-01T12:00:00-0000",
    "2023-12-01T12:00:00-00:00:00",
    "2023-12-01T12:00:00-000000",
    "2023-12-01 12:00:00-00:00",
    "20231201T120000-0000",
    "2023-W52-7T12:00:00-00:00",
    "2023-12-01T12:00-00:00",
])
def test_unknown_offset_refused(value):
    assert normalize_dt(value) is None
    assert parse_utc(value) is None


@pytest.mark.parametrize("value,expected", [
    # honest UTC spellings still attest
    ("2023-12-01T12:00:00+00:00", "2023-12-01T12:00:00+00:00"),
    ("2023-12-01T12:00:00+00", "2023-12-01T12:00:00+00:00"),
    ("2023-12-01T12:00:00Z", "2023-12-01T12:00:00+00:00"),
    # real negative offsets, incl. sub-hour, still attest
    ("2023-12-01T12:00:00-00:01", "2023-12-01T12:01:00+00:00"),
    ("2023-12-01T12:00:00-00:00:30", "2023-12-01T12:00:30+00:00"),
    ("2023-12-01T12:00:00-01:00", "2023-12-01T13:00:00+00:00"),
    ("2023-12-01T12:00:00+05:30", "2023-12-01T06:30:00+00:00"),
])
def test_honest_offsets_attest(value, expected):
    for parse in (normalize_dt, parse_utc):
        result = parse(value)
        assert result is not None
        assert result.isoformat() == expected
