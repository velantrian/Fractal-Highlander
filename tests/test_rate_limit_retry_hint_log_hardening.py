"""Hint/log hardening from the 2026-12-16 Strazh probe (1924a).

Confirmed gaps closed here: retry-after-ms double-dividing duration /
HTTP-date forms, thousands separators unread, >8-part runs silently
truncated, list / comma-joined header values ignored, secret shapes
leaking through _safe_log, a huge hostile __str__ built whole, header
keys lost behind a long invisible prefix, Mc non-virama marks inside a
unit, and calculate_recency_days attesting a phantom `now` type.
"""

import math
from datetime import date, datetime, timezone

import pytest

from core.datetime_utils import calculate_recency_days
from core.rate_limit_retry import (
    _parse_retry_after,
    _provider_hint_seconds,
    _safe_log,
)


class _Err(Exception):
    pass


def _with_headers(headers, message="rate limited"):
    err = _Err(message)
    err.response = type("R", (), {"headers": headers})()
    return err


def _hint(message):
    return _provider_hint_seconds(_Err(message))


# --- 1) retry-after-ms: only a bare number is milliseconds -------------

@pytest.mark.parametrize("raw,expected", [
    ("60000", 60.0),          # bare digit string: milliseconds
    (60000, 60.0),            # bare int: milliseconds
    ("60000ms", 60.0),        # duration form: already seconds once read
    ("60s", 60.0),            # duration form in seconds, not 0.06s
    ("1m", 60.0),
])
def test_retry_after_ms_forms_not_double_divided(raw, expected):
    assert _provider_hint_seconds(
        _with_headers({"retry-after-ms": raw})) == pytest.approx(expected)


def test_retry_after_ms_http_date_not_divided():
    hint = _provider_hint_seconds(_with_headers(
        {"retry-after-ms": "Wed, 21 Oct 2099 07:28:00 GMT"}))
    assert hint is not None and hint > 1e9  # honest ~2.3e9s, not /1000


# --- 2) thousands separators -------------------------------------------

@pytest.mark.parametrize("message,expected", [
    ("Please try again in 3,600 seconds", 3600.0),
    ("Please try again in 1,000,000ms", 1000.0),
    ("Please try again in 3_600 seconds", 3600.0),
    ("Please try again in 1,500ms", 1.5),
    # Decimal comma (German providers) still reads as a fraction.
    ("Please try again in 1,5s", 1.5),
    ("Please try again in 1,25s", 1.25),
])
def test_prose_thousands_separators(message, expected):
    assert _hint(message) == pytest.approx(expected)


@pytest.mark.parametrize("raw,expected", [
    ("3,600s", 3600.0),
    ("3_600 seconds", 3600.0),
    ("1,000,000ms", 1000.0),
    ("3,600", 3600.0),
    ("1,5s", 1.5),
])
def test_header_thousands_separators(raw, expected):
    assert _parse_retry_after(raw) == pytest.approx(expected)


# --- prose phrasings (natural, low false-positive risk) -----------------

@pytest.mark.parametrize("message,expected", [
    ("Please retry after 3600 seconds", 3600.0),
    ("Please try again after 3600 seconds", 3600.0),
    ("Rate limited. Wait 3600 seconds before retrying", 3600.0),
    ("Please try again in: 3600s", 3600.0),
    ("Please try again in about 3600 seconds", 3600.0),
    # Honest existing form and sentence boundary stay exact.
    ("Please try again in 5s. Your quota resets in 2 hours", 5.0),
])
def test_prose_phrasings(message, expected):
    assert _hint(message) == pytest.approx(expected)


# --- 3) runs over 8 parts are inf, never silently truncated -------------

def test_prose_run_over_eight_parts_is_inf():
    assert _hint("try again in " + " ".join(["1h"] * 9)) == math.inf


def test_header_run_over_eight_parts_is_inf_not_none():
    assert _parse_retry_after(" ".join(["1h"] * 9)) == math.inf


def test_exactly_eight_parts_still_exact():
    assert _hint("try again in " + " ".join(["1h"] * 8)) == 28800.0
    assert _parse_retry_after(" ".join(["1h"] * 8)) == 28800.0


# --- 4) list / comma-joined header values: the larger wins --------------

@pytest.mark.parametrize("raw,expected", [
    (["3600"], 3600.0),
    (["3600", "7200"], 7200.0),
    (("7200", "3600"), 7200.0),
    ("3600, 7200", 7200.0),
    ("3,600, 7,200", 7200.0),
])
def test_header_list_and_comma_joined(raw, expected):
    assert _provider_hint_seconds(
        _with_headers({"retry-after": raw})) == pytest.approx(expected)


def test_header_list_under_ms_name_converts_per_element():
    assert _provider_hint_seconds(
        _with_headers({"retry-after-ms": ["60000"]})) == 60.0
    assert _provider_hint_seconds(
        _with_headers({"retry-after-ms": ["60000ms"]})) == 60.0


# --- 5) _safe_log secret shapes ------------------------------------------

@pytest.mark.parametrize("payload,secret", [
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
    ("auth ghp_0123456789abcdefghij0123456789abcd", "ghp_0123"),
    ("key sk_live_0123456789abcdefghij", "sk_live_0123"),
    ("aws AKIAIOSFODNN7EXAMPLE here", "AKIAIOSFODNN7EXAMPLE"),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart",
     "eyJhbGciOiJIUzI1NiJ9"),
    ("password is hunter2secret", "hunter2secret"),
    ("x-custom-auth: mysecretvalue123", "mysecretvalue123"),
    # Already-redacted shapes stay redacted.
    ("api_key=supersecret123", "supersecret123"),
    ("Bearer abcdefghij123456", "abcdefghij123456"),
])
def test_safe_log_redacts_secret_shapes(payload, secret):
    out = _safe_log(payload)
    assert secret not in out
    assert "[REDACTED]" in out


def test_safe_log_keeps_honest_text():
    assert _safe_log("embeddings batch 42") == "embeddings batch 42"
    assert _safe_log("author: velan") == "author: velan"


# --- 6) huge hostile __str__ is never built ------------------------------

def test_safe_log_never_calls_hostile_str():
    calls = []

    class HugeStr:
        def __str__(self):
            calls.append(1)
            return "x" * 5_000_000

    out = _safe_log(HugeStr())
    assert calls == []  # refused without materialising the string
    assert len(out) <= 200


def test_safe_log_exact_scalars_still_readable():
    assert _safe_log(123) == "123"
    assert _safe_log("op-name") == "op-name"


# --- 7) header key behind a long invisible prefix ------------------------

@pytest.mark.parametrize("prefix_len", [60, 500])
def test_header_key_long_invisible_prefix(prefix_len):
    headers = {"\u200b" * prefix_len + "retry-after": "3600"}
    assert _provider_hint_seconds(_with_headers(headers)) == 3600.0


# --- 8) Mc non-virama marks inside a unit --------------------------------

def test_mc_mark_inside_unit_prose_and_header():
    assert _hint("try again in 3600\u093es") == 3600.0
    assert _parse_retry_after("3600\u093es") == 3600.0


# --- 9) calculate_recency_days phantom `now` types -----------------------

@pytest.mark.parametrize("now", [
    0,
    "1970-01-01T00:00:00+00:00",
    date(1970, 1, 1),
    True,
])
def test_recency_phantom_now_type_is_inf(now):
    assert calculate_recency_days(0, now=now) == math.inf


def test_recency_honest_now_still_exact():
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert calculate_recency_days(created, now=now) == 1.0
    # Naive datetime keeps the documented UTC assumption.
    assert calculate_recency_days(
        created, now=datetime(2026, 1, 2)) == 1.0
