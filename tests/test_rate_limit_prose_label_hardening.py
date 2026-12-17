"""Stated-limit label / bare / colon / date forms in prose (2026-12-16).

Confirmed holes: an error body stating the limit as a label
("Retry-After: 3600", '{"retry_after": 3600}', '"retryDelay":
"3600s"', "retryAfterSeconds: 3600"), a bare-seconds wait ("try again
in 3600"), a colon duration ("in 01:30") and a label date
("Retry-After: Wed, ... GMT", "retry_at: ...Z") all parsed as *no
hint*, so the retry fell back to the ~2s backoff and hammered a limit
the provider had just stated.  Reading these only lengthens the wait;
garbage, dates after a prose prefix and unrelated numbers stay unread.
"""
import asyncio
import math

import pytest

from core.rate_limit_retry import GraphitiRateLimitError, \
    _provider_hint_seconds, with_rate_limit_retry


class _Err(Exception):
    pass


def _hint(message):
    return _provider_hint_seconds(_Err(message))


@pytest.mark.parametrize("message,expected", [
    ("Rate limit exceeded. Retry-After: 3600", 3600.0),
    ("Rate limit exceeded. Retry-After: 3600 seconds", 3600.0),
    ('{"error": {"retry_after": 3600}}', 3600.0),
    ("retry_after=3600", 3600.0),
    ("retryAfterSeconds: 3600", 3600.0),
    ("retry_after_seconds: 3600", 3600.0),
    ('"retryDelay": "3600s"', 3600.0),
    ("retry_delay: 60", 60.0),
    ("retry_in_seconds: 45", 45.0),
    ("retry-after: 3,600", 3600.0),
    # "-ms" label: bare number is milliseconds, duration is not divided.
    ("retry-after-ms: 3600000", 3600.0),
    ("retry_after_ms=3600000", 3600.0),
    ("retryAfterMilliseconds: 3600000", 3600.0),
    ("retry-after-ms: 60s", 60.0),
    # Bare seconds / colon durations after an explicit prefix.
    ("Please try again in 3600", 3600.0),
    ("Please try again in 3600.", 3600.0),
    ("Please try again in about 3600", 3600.0),
    ("Please wait: 3600", 3600.0),
    ("Please try again in 01:30", 90.0),
    ("Please try again in 1:00:00", 3600.0),
    ("Please try again in 90:00", 5400.0),
    # Several explicit prefixes: the larger stated limit wins.
    ("try again in 5s. Retry-After: 3600", 3600.0),
    ("Retry-After: 3600. try again in 5s", 3600.0),
    # Quota-reset sentence carries no explicit prefix: stays out.
    ("Please try again in 5s. Your quota resets in 2 hours", 5.0),
])
def test_stated_limit_forms_read(message, expected):
    assert _hint(message) == pytest.approx(expected)


@pytest.mark.parametrize("message", [
    "Rate limit exceeded for model x, limit 3600 requests",
    "error 429: too many requests",
    "Please try again in 1.5.2s",
    "Please try again in 1:99",
    "Please try again in 1:2",
    "retry_after: soon",
    "Your quota resets in 2 hours",
    "xretry_after: 3600",
    "retry_afterx: 3600",
    "waiting 3600 seconds",
    # Bare number before a word: the duration run refused the unit,
    # so the bare value must not attest seconds ("2 months" != 2s).
    "Please try again in 2 months",
    "Please try again in 3600 requests",
    # A date after a prose prefix is not a stated wait.
    "try again in 2026-12-16",
    "try again in 2099-10-21T07:28:00Z",
])
def test_garbage_stays_no_hint(message):
    assert _hint(message) is None


def test_label_http_date_reads():
    hint = _hint("Retry-After: Wed, 21 Oct 2099 07:28:00 GMT")
    assert hint is not None and math.isfinite(hint) and hint > 0


@pytest.mark.parametrize("message", [
    "Retry-After: Wed, 21 Oct 2099 07:28:00",   # no zone stated
    "retry_at: 2099-10-21T07:28:00",            # no offset stated
])
def test_label_date_without_zone_is_inf_not_utc(message):
    assert _hint(message) == math.inf


@pytest.mark.parametrize("message", [
    "retry_at: 2099-10-21T07:28:00Z",
    "reset_at: 2099-10-21T07:28:00+00:00",
])
def test_label_iso_moment_reads(message):
    hint = _hint(message)
    assert hint is not None and math.isfinite(hint) and hint > 0


def test_label_past_moment_is_zero_not_negative():
    assert _hint("retry_at: 2020-01-01T00:00:00Z") == 0.0


def test_label_hint_over_budget_raises_without_retry():
    calls = 0

    async def op():
        nonlocal calls
        calls += 1
        raise GraphitiRateLimitError("Retry-After: 3600")

    with pytest.raises(GraphitiRateLimitError):
        asyncio.run(with_rate_limit_retry(
            op, op_name="x", max_total_sleep=90.0))
    assert calls == 1  # stated limit honoured: no early second attempt
