"""2026-12-16 probe: payload node cap did not bound chars; surrogate
keys rendered duplicate JSON keys (silent loss); __class__ bool spoof
attested True; 4 Me marks raw; truncated-middle scan copied the whole
middle. Datetime: __class__ spoofs of date/str/int/float raised instead
of fail-closed None; tzinfo with unknown offset silently became UTC.
"""
import json
import tracemalloc
from datetime import date, datetime, timezone, tzinfo

import pytest

from core.datetime_utils import normalize_dt
from core.prompt_boundary import build_memory_user_content, serialize_prompt_payload


def test_payload_total_chars_bounded():
    with pytest.raises(ValueError):
        serialize_prompt_payload({"x": "A" * 2_000_000})
    with pytest.raises(ValueError):
        serialize_prompt_payload({"K" * 2_000_000: 1})
    with pytest.raises(ValueError):
        serialize_prompt_payload(["A" * 10_000] * 1_000)
    with pytest.raises(ValueError):
        serialize_prompt_payload({"x": 10**5000})


def test_payload_honest_large_still_renders():
    rendered = serialize_prompt_payload({"x": "A" * 600_000, "y": "B" * 200_000})
    assert json.loads(rendered)["x"] == "A" * 600_000


def test_surrogate_key_duplicate_refused():
    with pytest.raises(ValueError):
        serialize_prompt_payload({"\ud800": "first", "\ufffd": "second"})
    rendered = serialize_prompt_payload({"\ud800": "only"})
    assert json.loads(rendered) == {"\ufffd": "only"}


def test_bool_class_spoof_refused():
    class SpoofBool:
        __class__ = bool

    with pytest.raises(TypeError):
        serialize_prompt_payload({"x": SpoofBool()})
    assert serialize_prompt_payload({"x": True}) == '{"x":true}'


@pytest.mark.parametrize("cp", [0x1ABE, 0xA670, 0xA671, 0xA672])
def test_remaining_enclosing_marks_escaped(cp):
    rendered = serialize_prompt_payload("velan" + chr(cp))
    assert chr(cp) not in rendered
    assert json.loads(rendered) == "velan" + chr(cp)


def test_truncated_middle_scan_does_not_copy_whole_middle():
    mem = " " * 20_000_000
    tracemalloc.start()
    try:
        out = build_memory_user_content("hi", mem)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert '"memory_context":' not in out
    assert peak < 5_000_000  # head/tail only, not the 20M middle


def test_truncated_middle_visible_still_found():
    mem = " " * 400_000 + "важный факт" + " " * 400_000
    out = build_memory_user_content("hi", mem)
    assert "важный факт" in out
    assert "memory_context_truncated" in out


@pytest.mark.parametrize("cls", [date, str, int, float])
def test_datetime_class_spoofs_fail_closed(cls):
    class Spoof:
        __class__ = cls

    assert normalize_dt(Spoof()) is None


def test_datetime_wrapper_returning_spoof_fail_closed():
    class Spoof:
        __class__ = date

    class Wrapper:
        def to_native(self):
            return Spoof()

    assert normalize_dt(Wrapper()) is None


def test_unknown_offset_tzinfo_not_utc():
    class Unknown(tzinfo):
        def utcoffset(self, dt):
            return None

    assert normalize_dt(datetime(2024, 1, 2, 12, tzinfo=Unknown())) is None
    # Truly naive keeps the documented UTC assumption.
    assert normalize_dt(datetime(2024, 1, 2, 12)) == datetime(
        2024, 1, 2, 12, tzinfo=timezone.utc)
