"""Rate-limit hint / datetime boundary hardening (2026-12-16 probe).

Confirmed holes: Turkish dotless/dotted i in a hint unit raised KeyError
masking the rate limit; the 512-key header scan silently dropped a larger
stated limit; a Retry-After value padded past 128 raw chars read as no
hint; an HTTP-date with an unknown/garbage zone was attested as UTC; a
basic-format time digit-run of length 3/5/8+ had digits eaten as a
separator or as a fraction without a dot.
"""
import math
from datetime import datetime, timezone

import pytest

from core.datetime_utils import normalize_dt
from core.rate_limit_retry import _parse_retry_after, _provider_hint_seconds


class _Resp:
    def __init__(self, headers):
        self.headers = headers


class _Err(Exception):
    def __init__(self, headers=None, message="rate limited"):
        super().__init__(message)
        self.response = _Resp(headers) if headers is not None else None


# --- 1. ı / İ unit twins must not mask the rate limit -------------------

@pytest.mark.parametrize("message", [
    "try again in 5 mın",          # U+0131 dotless i
    "try again in 5mİn",           # U+0130 dotted capital I
    "try again in 5 MİNUTES",
    "try again in 2 mınutes",
])
def test_turkish_i_unit_reads_as_minutes(message):
    assert _provider_hint_seconds(_Err(message=message)) == (
        120.0 if message.startswith("try again in 2") else 300.0)


def test_turkish_i_unit_in_retry_after_value():
    assert _parse_retry_after("5 mın") == 300.0


# --- 2. Header scan cap must not silently drop a larger limit ----------

def test_header_beyond_scan_cap_is_inf_not_silence():
    headers = {f"x-filler-{i}": "1" for i in range(512)}
    headers["retry-after"] = "3600"
    assert _provider_hint_seconds(_Err(headers)) == math.inf


def test_smaller_hint_in_scan_does_not_win_over_unscanned():
    headers = {"retry-after": "5"}
    headers.update({f"x-filler-{i}": "1" for i in range(511)})
    headers["RETRY-AFTER"] = "3600"
    assert _provider_hint_seconds(_Err(headers)) == math.inf


def test_headers_at_scan_cap_still_read():
    headers = {f"x-filler-{i}": "1" for i in range(511)}
    headers["retry-after"] = "3600"
    assert _provider_hint_seconds(_Err(headers)) == 3600.0


# --- 3. Padded Retry-After value still states its limit ----------------

@pytest.mark.parametrize("raw", [
    "3600" + " " * 200,
    " " * 200 + "3600",
    "\u200b" * 200 + "3600",
    "3600" + "\u200b" * 200,
])
def test_padded_retry_after_value_reads(raw):
    assert _parse_retry_after(raw) == 3600.0


def test_cleaned_value_over_cap_is_inf_not_none():
    assert _parse_retry_after("9" * 200 + "s") == math.inf


def test_value_beyond_scan_is_inf_not_none():
    assert _parse_retry_after(" " * 5000 + "3600") == math.inf


# --- 4. HTTP-date with unknown zone is not UTC --------------------------

@pytest.mark.parametrize("zone", ["-0000", "XYZ", "A", "MSK", "BST",
                                  "+05:00", ""])
def test_http_date_unknown_zone_is_inf(zone):
    raw = f"Wed, 21 Oct 2099 07:28:00 {zone}".strip()
    assert _parse_retry_after(raw) == math.inf


@pytest.mark.parametrize("zone", ["GMT", "UT", "UTC", "Z", "+0000"])
def test_http_date_known_zone_still_reads(zone):
    hint = _parse_retry_after(f"Wed, 21 Oct 2099 07:28:00 {zone}")
    assert hint is not None and math.isfinite(hint) and hint > 0


def test_http_date_known_offset_still_reads():
    gmt = _parse_retry_after("Wed, 21 Oct 2099 07:28:00 GMT")
    plus5 = _parse_retry_after("Wed, 21 Oct 2099 07:28:00 +0500")
    assert gmt - plus5 == pytest.approx(5 * 3600, abs=2)


# --- 5. Basic time digit-run must be 2/4/6 ------------------------------

@pytest.mark.parametrize("value", [
    "2023-12-01T123Z",
    "2023-12-01T12345Z",
    "2023-12-01T123+05:00",
    "2023-12-01T1234567Z",
    "2023-12-01T12345678Z",
    "2023-12-01T12345678",
    "2023-12-01T1234567890123",
    "2023-12-01 12345678",
    "20231201T123Z",
])
def test_basic_time_odd_digit_run_refused(value):
    assert normalize_dt(value) is None


@pytest.mark.parametrize("value,expected", [
    ("2023-12-01T12Z", datetime(2023, 12, 1, 12, tzinfo=timezone.utc)),
    ("2023-12-01T1234Z",
     datetime(2023, 12, 1, 12, 34, tzinfo=timezone.utc)),
    ("2023-12-01T123456Z",
     datetime(2023, 12, 1, 12, 34, 56, tzinfo=timezone.utc)),
    ("2023-12-01T123456.78Z",
     datetime(2023, 12, 1, 12, 34, 56, 780000, tzinfo=timezone.utc)),
    ("2023-12-01T12:34:56Z",
     datetime(2023, 12, 1, 12, 34, 56, tzinfo=timezone.utc)),
])
def test_basic_time_honest_runs_still_read(value, expected):
    assert normalize_dt(value) == expected
