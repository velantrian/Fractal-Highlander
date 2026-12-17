"""Non-ASCII digit twins and overflowing UTC-offset components must
not attest a moment: fullwidth/Devanagari digits parsed as the same
timestamp under a twin spelling, and +00:60 silently carried to
+01:00 (a quiet rewrite of the stated moment)."""
import pytest

from core.datetime_utils import normalize_dt


@pytest.mark.parametrize("value", [
    "２０２６-12-15T12:00:00+00:00",      # fullwidth year
    "२०२६-12-15T12:00:00+00:00",        # Devanagari year
    "𝟚𝟘𝟚𝟞-12-15T12:00:00+00:00",        # mathematical digits
    "2026-12-15T12:00:00+００:00",        # fullwidth offset
    "2026-12-15T12:00:00+00:60",         # offset minutes carry
    "2026-12-15T12:00:00+00:99",
    "2026-12-15T12:00:00+0060",          # basic-format carry
    "2026-12-15T12:00:00+00:00:60",      # offset seconds carry
    "2026-12-15T12:00:00+00:00:99",
    "2026-12-15T12:00:00-00:60",
])
def test_twin_and_carry_spellings_refused(value):
    assert normalize_dt(value) is None


@pytest.mark.parametrize("value,expected", [
    ("2026-12-15T12:00:00+00:00", "2026-12-15T12:00:00+00:00"),
    ("2026-12-15T12:00:00.123456+14:00", "2026-12-14T22:00:00.123456+00:00"),
    ("2026-12-15T12:00:00+00:00:30", "2026-12-15T11:59:30+00:00"),
    ("2026-12-15", "2026-12-15T00:00:00+00:00"),
    ("2026-12-15T12:00:00Z", "2026-12-15T12:00:00+00:00"),
    ("20261215T120000+0000", "2026-12-15T12:00:00+00:00"),
])
def test_honest_spellings_still_attest(value, expected):
    result = normalize_dt(value)
    assert result is not None and result.isoformat() == expected
