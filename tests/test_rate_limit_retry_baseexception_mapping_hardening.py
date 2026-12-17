"""BaseException masking, mapping headers and wait-for prose forms.

Confirmed holes (2026-12-17 probe): a response/headers descriptor or
a headers get() raising a BaseException subclass escaped the old
``except Exception`` guards and masked the rate limit with its
secret-carrying exception; a non-dict mapping read only through six
get() spellings missed a case-sensitive stack's "Retry-after"; the
prose forms "wait for 3600 seconds", "a hundred seconds" and "one
and a half hours" read as no hint and retried early; and a float
sleep bound of 1e308 passed validation (the int ceiling did not
apply) and would hang the retry.  Reading a stated limit only ever
lengthens the wait; garbage and quota-reset sentences stay unread.
"""
import math
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest

from core.rate_limit_retry import _provider_hint_seconds, \
    with_rate_limit_retry

SECRET = "plainsecretvalue123"


class _Boom(BaseException):
    pass


def _err(message="slow down", headers=None):
    response = MagicMock()
    response.headers = headers or {}
    return openai.RateLimitError(
        message=message, response=response, body=None)


class _EvilResponseErr(openai.RateLimitError):
    @property
    def response(self):
        raise _Boom(SECRET)


def test_response_baseexception_does_not_mask_rate_limit():
    err = _EvilResponseErr.__new__(_EvilResponseErr)
    BaseException.__init__(err, "try again in 3600s")
    # Prose hint still read; the secret never escapes.
    assert _provider_hint_seconds(err) == 3600.0


def test_headers_get_baseexception_falls_back_to_prose():
    class Headers:  # get()-only object, no items()
        def get(self, key):
            if "retry" in key.lower():
                raise _Boom(SECRET)
            return None

    assert _provider_hint_seconds(
        _err("try again in 3600s", Headers())) == 3600.0


def test_headers_items_baseexception_falls_back_to_get():
    class Headers:
        def items(self):
            raise _Boom(SECRET)

        def get(self, key):
            return {"retry-after": "3600"}.get(key)

    assert _provider_hint_seconds(_err(headers=Headers())) == 3600.0


def test_mapping_headers_any_case_spelling_and_larger_wins():
    class Headers:
        def __init__(self, data):
            self._data = data

        def get(self, key):
            return self._data.get(key)

        def items(self):
            return list(self._data.items())

    assert _provider_hint_seconds(_err(headers=Headers(
        {"Retry-after": "3600"}))) == 3600.0
    assert _provider_hint_seconds(_err(headers=Headers(
        {"rEtRy-AfTeR": "5", "RETRY-AFTER": "3600"}))) == 3600.0
    # "-mS" spelling still means milliseconds for a bare number.
    assert _provider_hint_seconds(_err(headers=Headers(
        {"retry-after-mS": "3600000"}))) == 3600.0


def test_mapping_headers_over_scan_cap_is_inf_not_silence():
    class Headers:
        def get(self, key):
            return None

        def items(self):
            yield "retry-after", "5"
            for i in range(512):
                yield f"x-filler-{i}", "1"
            yield "Retry-After", "3600"

    assert _provider_hint_seconds(
        _err(headers=Headers())) == math.inf


@pytest.mark.parametrize("message,expected", [
    ("Please wait for 3600 seconds before retrying", 3600.0),
    ("Please wait for an hour", 3600.0),
    ("wait for about two minutes", 120.0),
    ("try again in a hundred seconds", 100.0),
    ("try again in a thousand seconds", 1000.0),
    ("try again in one and a half hours", 5400.0),
    ("try again in 2 and a quarter minutes", 135.0),
    # Honest neighbours stay unread / exact.
    ("wait for the window to reset", None),
    ("try again in a hundred", None),
    ("Please try again in 5s. Your quota resets in 2 hours", 5.0),
])
def test_wait_for_and_spelled_scale_prose_forms(message, expected):
    assert _provider_hint_seconds(_err(message)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [
    {"base_sleep": 1e308},
    {"max_sleep": 1e13},
    {"max_total_sleep": float("inf")},
])
async def test_huge_float_bounds_rejected_before_any_call(kwargs):
    op = AsyncMock(return_value="ok")
    with pytest.raises(ValueError):
        await with_rate_limit_retry(
            lambda: op(), op_name="x", **kwargs)
    op.assert_not_called()


@pytest.mark.asyncio
async def test_callback_baseexception_does_not_mask_rate_limit(caplog):
    op = AsyncMock(side_effect=[_err("slow"), "ok"])

    async def fake_sleep(seconds):
        pass

    async def callback(sleep_s, attempt):
        raise _Boom(SECRET)

    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep):
        out = await with_rate_limit_retry(
            lambda: op(), op_name="x", on_rate_limit=callback,
            base_sleep=0.01, max_sleep=0.01, max_total_sleep=10.0)
    assert out == "ok" and op.call_count == 2
    assert SECRET not in caplog.text
