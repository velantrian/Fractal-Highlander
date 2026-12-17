"""Spelled-out rate-limit waits must not be retried early.

2026-12-17 probe HOLES=15/16: "try again in two minutes" / "an hour"
/ "half an hour" / RU "через две минуты" / "через полчаса" read as
no hint (fallback ~2s backoff), and "1/2 hour" read as a bare 1s.
Vague quantifiers ("a few minutes") state no exact wait and stay
unread; honest digit forms are unchanged.
"""

import pytest

from core.rate_limit_retry import _parse_retry_after, _provider_hint_seconds


class _Err(Exception):
    pass


@pytest.mark.parametrize("message,expected", [
    ("try again in two minutes", 120.0),
    ("try again in sixty seconds", 60.0),
    ("try again in an hour", 3600.0),
    ("try again in a minute", 60.0),
    ("try again in half an hour", 1800.0),
    ("try again in quarter of an hour", 900.0),
    ("try again in 1/2 hour", 1800.0),
    ("try again in ½ hour", 1800.0),
    ("retry after one hour", 3600.0),
    ("wait ten seconds before retrying", 10.0),
    ("try again in twenty-five seconds", 25.0),
    ("try again in twenty five seconds", 25.0),
    ("try again in one hundred seconds", 100.0),
    ("try again in a dozen seconds", 12.0),
    ("try again in 2 dozen seconds", 24.0),
    ("try again in one hour thirty minutes", 5400.0),
    ("повторите через минуту", 60.0),
    ("повторите через две минуты", 120.0),
    ("повторите через час", 3600.0),
    ("повторите через полчаса", 1800.0),
    ("повторите через 5 минут", 300.0),
    ("через десять секунд", 10.0),
    # Controls: vague / digit forms unchanged.
    ("try again in a few minutes", None),
    ("try again in 5 minutes", 300.0),
    ("try again in 6m0s. Your quota resets in 2 hours", 360.0),
])
def test_spelled_prose_hint(message, expected):
    got = _provider_hint_seconds(_Err(message))
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


@pytest.mark.parametrize("raw,expected", [
    ("two minutes", 120.0),
    ("an hour", 3600.0),
    ("half an hour", 1800.0),
    ("1/2 hour", 1800.0),
    ("3600s", 3600.0),
    ("soon", None),
    ("a few minutes", None),
])
def test_spelled_header_hint(raw, expected):
    got = _parse_retry_after(raw)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)
