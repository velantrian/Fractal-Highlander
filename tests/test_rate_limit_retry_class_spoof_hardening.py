"""Hostile __class__ descriptor must not mask the rate limit.

Confirmed hole (2026-12-17 probe, HOLES=20/20): isinstance consults
the instance's __class__ attribute, so a header key/value (or log
value) whose __class__ property raises KeyboardInterrupt/SystemExit
with a secret in the message escaped _parse_retry_after,
_header_name, _safe_text and _safe_log verbatim -- masking the rate
limit or killing the process.  Classification now goes through
_isinstance_safe; a value whose class cannot be read is not ours.
Honest hints are unchanged.
"""
import pytest

from core.rate_limit_retry import _header_name, _parse_retry_after, \
    _provider_hint_seconds, _safe_log, _safe_text

SECRET = "SECRET-XYZ"


class _Boom(BaseException):
    pass


class _Spoof:
    def __init__(self, exc):
        self._exc = exc

    @property
    def __class__(self):
        raise self._exc


_EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET), _Boom(SECRET)]


@pytest.mark.parametrize("exc", _EXCS)
def test_parse_retry_after_class_spoof(exc):
    assert _parse_retry_after(_Spoof(exc)) is None


@pytest.mark.parametrize("exc", _EXCS)
def test_header_name_class_spoof(exc):
    assert _header_name(_Spoof(exc)) is None


@pytest.mark.parametrize("exc", _EXCS)
def test_safe_text_and_log_class_spoof(exc):
    assert SECRET not in _safe_text(_Spoof(exc))
    assert SECRET not in _safe_log(_Spoof(exc))


@pytest.mark.parametrize("exc", _EXCS)
def test_provider_hint_hostile_header_key_and_value(exc):
    class _Resp:
        pass

    class _Err(Exception):
        pass

    err = _Err("rate limited")
    resp = _Resp()
    resp.headers = {_Spoof(exc): "3600", "Retry-After": _Spoof(exc)}
    err.response = resp
    assert _provider_hint_seconds(err) is None


@pytest.mark.parametrize("exc", _EXCS)
def test_provider_hint_spoof_headers_mapping(exc):
    class _Resp:
        pass

    class _Err(Exception):
        pass

    err = _Err("rate limited")
    resp = _Resp()
    resp.headers = _Spoof(exc)
    err.response = resp
    assert _provider_hint_seconds(err) is None


def test_honest_hints_unchanged():
    assert _parse_retry_after("3600") == 3600.0
    assert _parse_retry_after([60, 3600]) == 3600.0
    assert _header_name("Retry-After") == "retry-after"
    assert _safe_text("hello") == "hello"
