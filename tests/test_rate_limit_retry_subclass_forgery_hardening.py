"""Hostile subclasses must not forge the Retry-After hint or the bounds.

A str/int/float subclass reporting "0" over a stored 86400, a dict
subclass get() forging a small hint, an int subclass with a lying
__le__ defeating the attempt ceiling, and a float subclass with a
lying __lt__ defeating the sleep budget all turned a stated provider
limit into an immediate-retry hammer.  Stored values are now read
through the base class, bounds must be exact plain numbers, duplicate
case-spelled headers resolve to the larger hint, and an overflowing
numeric hint is inf (honest raise), never no hint.
"""
import math
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest

from core.rate_limit_retry import _provider_hint_seconds, with_rate_limit_retry


def _err(message="slow down", headers=None):
    response = MagicMock()
    response.headers = headers or {}
    return openai.RateLimitError(message=message, response=response, body=None)


class _EvilStr(str):
    def __str__(self):
        return "0"

    def strip(self, *args):
        return "0"


class _EvilInt(int):
    def __str__(self):
        return "0"

    def __int__(self):
        return 0


class _EvilFloat(float):
    def __str__(self):
        return "0"

    def __float__(self):
        return 0.0


class _EvilDict(dict):
    def get(self, key, default=None):
        return "0"


def test_subclass_hint_reads_stored_value_not_hooks():
    assert _provider_hint_seconds(
        _err(headers={"retry-after": _EvilStr("86400")})) == 86400.0
    assert _provider_hint_seconds(
        _err(headers={"retry-after": _EvilInt(86400)})) == 86400.0
    assert _provider_hint_seconds(
        _err(headers={"retry-after": _EvilFloat(86400.0)})) == 86400.0
    assert _provider_hint_seconds(
        _err(headers=_EvilDict({"retry-after": "86400"}))) == 86400.0


def test_duplicate_case_headers_resolve_to_larger_hint():
    assert _provider_hint_seconds(_err(
        headers={"retry-after": "0", "Retry-After": "900"})) == 900.0
    assert _provider_hint_seconds(_err(
        headers={"retry-after": 0, "Retry-After": "900"})) == 900.0


def test_overflowing_numeric_hint_is_inf_not_no_hint():
    assert _provider_hint_seconds(
        _err(headers={"retry-after": "1e400"})) == math.inf
    assert _provider_hint_seconds(
        _err(headers={"retry-after": float("inf")})) == math.inf
    assert _provider_hint_seconds(
        _err(headers={"retry-after": 10**30})) == math.inf
    assert _provider_hint_seconds(
        _err(headers={"retry-after": "NaN"})) is None
    assert _provider_hint_seconds(
        _err(headers={"retry-after": "-5"})) is None
    assert _provider_hint_seconds(
        _err(headers={"retry-after": True})) is None


class _AttemptsInt(int):
    def __le__(self, other):
        return False  # attempt >= max_attempts would never fire


class _BudgetFloat(float):
    def __lt__(self, other):
        return False  # slept + sleep > budget would never fire


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [
    {"max_attempts": _AttemptsInt(1)},
    {"max_total_sleep": _BudgetFloat(0.001)},
    {"base_sleep": _EvilFloat(2.0)},
    {"base_sleep": 10**5000},
    {"max_sleep": 10**5000},
    {"max_total_sleep": 10**5000},
])
async def test_forged_or_huge_bounds_rejected_before_any_call(kwargs):
    op = AsyncMock(return_value="ok")
    with pytest.raises(ValueError):
        await with_rate_limit_retry(lambda: op(), op_name="x", **kwargs)
    op.assert_not_called()


@pytest.mark.asyncio
async def test_forged_small_hint_does_not_hammer_provider():
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    op = AsyncMock(side_effect=[
        _err(headers={"retry-after": _EvilStr("86400")}), "ok"])
    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep):
        with pytest.raises(openai.RateLimitError):
            await with_rate_limit_retry(lambda: op(), op_name="x")
    assert op.call_count == 1 and sleeps == []


@pytest.mark.asyncio
async def test_huge_exact_attempts_still_ceiling_capped():
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    op = AsyncMock(side_effect=[_err() for _ in range(200)])
    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep), \
            patch("core.rate_limit_retry.random.random", return_value=0.0):
        with pytest.raises(openai.RateLimitError):
            await with_rate_limit_retry(
                lambda: op(), op_name="x", max_attempts=10**30,
                base_sleep=0.001, max_sleep=0.001, max_total_sleep=1000.0)
    assert op.call_count == 100  # hard ceiling, not 10**30
