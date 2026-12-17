"""Wrapper/depth/tzinfo forgery at the datetime boundary (2026-12-15).

A str/int/date subclass carrying to_native() attested a forged moment
unrelated to its stored value; a negative _depth defeated the recursion
cap; overprecise fractions bypassed via comma/basic/no-seconds forms;
a flip-flopping tzinfo changed offset between check and conversion.
"""
from datetime import date, datetime, timedelta, timezone, tzinfo

from core.datetime_utils import normalize_dt

FORGED = datetime(2030, 1, 1, tzinfo=timezone.utc)


def test_str_int_date_subclass_to_native_cannot_forge_moment():
    class S(str):
        def to_native(self):
            return FORGED

    class I(int):
        def to_native(self):
            return FORGED

    class D(date):
        def to_native(self):
            return FORGED

    assert normalize_dt(S("2024-01-02T03:04:05Z")) == datetime(
        2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert normalize_dt(I(0)) == datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert normalize_dt(D(2024, 1, 2)) == datetime(
        2024, 1, 2, tzinfo=timezone.utc)


def test_wrapper_minting_string_or_number_is_refused():
    class WStr:
        def to_native(self):
            return "2030-01-01T00:00:00Z"

    class WInt:
        def to_native(self):
            return 1893456000

    class WDate:
        def to_native(self):
            return date(2024, 1, 2)

    assert normalize_dt(WStr()) is None
    assert normalize_dt(WInt()) is None
    assert normalize_dt(WDate()) == datetime(2024, 1, 2, tzinfo=timezone.utc)


def test_bad_depth_cannot_defeat_recursion_cap():
    class W:
        def to_native(self):
            return W()

    for bad in (-100000, -1, 5, "x", None, 1.5, True):
        assert normalize_dt(W(), _depth=bad) is None


def test_overprecise_fraction_all_forms_refused():
    for s in (
        "2024-01-02T03:04:05,1234567+00:00",
        "2024-01-02T03:04.1234567+00:00",
        "20240102T030405.1234567+00:00",
        "2024-01-02T03:04:05+00:00:30.1234567",
    ):
        assert normalize_dt(s) is None, s
    assert normalize_dt("2024-01-02T03:04:05.123456+00:00") == datetime(
        2024, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)


def test_flip_flopping_tzinfo_offset_captured_once():
    class Flip(tzinfo):
        def __init__(self):
            self.calls = 0

        def utcoffset(self, dt):
            self.calls += 1
            return timedelta(0) if self.calls == 1 else timedelta(hours=12)

        def dst(self, dt):
            return timedelta(0)

    flip = Flip()
    result = normalize_dt(datetime(2024, 1, 2, 12, 0, tzinfo=flip))
    # First (checked) offset is 0, so the attested moment stays 12:00 UTC.
    assert result == datetime(2024, 1, 2, 12, 0, tzinfo=timezone.utc)
    assert flip.calls == 1


def test_timedelta_subclass_offset_uses_stored_fields():
    class TD(timedelta):
        def total_seconds(self):
            return 0

    class TDTZ(tzinfo):
        def utcoffset(self, dt):
            return TD(hours=12)

        def dst(self, dt):
            return timedelta(0)

    assert normalize_dt(datetime(2024, 1, 2, 12, 0, tzinfo=TDTZ())) == \
        datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)
