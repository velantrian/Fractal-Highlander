"""Stated rate limits in other honest spellings must not be retried early.

2026-12-16 probe: a Retry-After of "3600s",
"60 seconds", "6m0s", a retry-after-ms header, and prose
"try again in 1,5s" / ".5s" / "5s and6s" all parsed as *no hint*, so
the retry fell back to a ~2s backoff and hammered a limit the provider
had just stated.  Reading these forms only ever lengthens the wait;
garbage still yields no hint and ordinary backoff.
"""

import pytest

from core.rate_limit_retry import _parse_retry_after, _provider_hint_seconds


class _Err(Exception):
    pass


def _with_headers(headers, message="rate limited"):
    err = _Err(message)
    err.response = type("R", (), {"headers": headers})()
    return err


@pytest.mark.parametrize("raw,expected", [
    ("3600s", 3600.0),
    ("60 seconds", 60.0),
    ("1m", 60.0),
    ("6m0s", 360.0),
    ("1h 30m", 5400.0),
    ("500ms", 0.5),
    ("1,5s", 1.5),
    (".5s", 0.5),
    ("5s and 6s", 11.0),
])
def test_retry_after_duration_forms(raw, expected):
    assert _parse_retry_after(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", [
    b"", b"soon", b"\xff\xfe", "soon", "5 parsecs", "s", "-5s",
    "5s later maybe", "1.5.2s",
])
def test_retry_after_garbage_still_no_hint(raw):
    assert _parse_retry_after(raw) is None


def test_retry_after_ms_header():
    assert _provider_hint_seconds(
        _with_headers({"retry-after-ms": "3600000"})) == 3600.0
    assert _provider_hint_seconds(
        _with_headers({"Retry-After-Ms": 1500})) == 1.5
    # Both explicit headers present: the larger stated wait wins.
    assert _provider_hint_seconds(_with_headers(
        {"retry-after": "5", "retry-after-ms": "3600000"})) == 3600.0
    assert _provider_hint_seconds(_with_headers(
        {"retry-after": "3600", "retry-after-ms": "5000"})) == 3600.0


def test_retry_after_ms_mapping_headers():
    class Headers:
        def get(self, key):
            return {"retry-after-ms": "2000"}.get(key.lower())

    assert _provider_hint_seconds(_with_headers(Headers())) == 2.0


@pytest.mark.parametrize("message,expected", [
    ("try again in 1,5s", 1.5),
    ("try again in .5s", 0.5),
    ("try again in 5s and6s", 11.0),
    ("try again in 5 Sekunden", 5.0),
    ("try again in 2 Minuten", 120.0),
    ("try again in 1 Stunde", 3600.0),
    # Honest forms that already worked stay exact.
    ("Please try again in 6m0s.", 360.0),
    ("try again in 5s, 6s", 11.0),
    ("try again in 5s. Your quota resets in 2 hours", 5.0),
])
def test_prose_hint_forms(message, expected):
    assert _provider_hint_seconds(_Err(message)) == pytest.approx(expected)
