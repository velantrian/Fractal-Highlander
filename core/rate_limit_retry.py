"""Bounded retries for rate-limited, repeat-safe operations.

Callers must only pass operations that are safe to repeat.  In particular a
Graphiti ``add_episode`` call is *not* repeat-safe: a rate-limit error can
surface after the episode (and its derived objects) were already stored, so
repeating it can duplicate memory.  Chat and ingest therefore do not retry
that call; this helper is for repeat-safe work such as embedding generation.

Two bounds keep a fast answer fast and a background job honest:

* ``max_sleep`` caps one exponential-backoff sleep, and
* ``max_total_sleep`` caps the sum of all sleeps.

A provider hint longer than the remaining budget is not silently shortened
(retrying early only hammers a limit the provider just stated) and is not
slept through either: the original rate-limit error is raised immediately so
the caller can report/defer honestly instead of blocking for, say, an hour.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Awaitable, Callable, TypeVar

import openai
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RATE_LIMIT_ERRORS = (openai.RateLimitError, GraphitiRateLimitError)

# "Please try again in 500ms" / "in 1.5s" / "in 6m0s" / "in 2 minutes".
# Units are matched longest-first so "500ms" is milliseconds, never 500 minutes.
_HINT_SEGMENT_RE = re.compile(r"try again in\s+([0-9][0-9a-z.\s]*)", re.IGNORECASE)
_HINT_PART_RE = re.compile(
    r"(?<![0-9.])(\d+(?:\.\d+)?)\s*"  # "1.5.2s" is garbage, not 5.2s
    r"(milliseconds|millisecond|ms|hours|hour|hrs|hr|h|minutes|minute|mins|min|seconds|second|secs|sec|m|s)"
    r"(?![a-zA-Z])",  # digit may follow ("6m0s"); a letter may not ("2 months")
    re.IGNORECASE,
)
_UNIT_SECONDS = {"ms": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
                 "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
                 "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
                 "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0}


# Hard ceilings regardless of caller-supplied bounds: a tiny base_sleep
# with a huge max_attempts otherwise hammers the provider tens of
# thousands of times inside the nominal sleep budget (measured ~15k
# calls in 0.5s), because near-zero sleeps never spend the budget.
MAX_ATTEMPTS_CEILING = 100
MIN_SLEEP_SECONDS = 0.05
MAX_CALLBACK_SECONDS = 10.0
_HINT_SCAN_CHARS = 4000


def _safe_text(value, limit: int = 4000) -> str:
    """Bounded plain text a hostile object cannot turn into a masking error.

    Stored characters are read through the base class, so a str subclass
    whose __str__/__getitem__ lies cannot forge the text, and an exact str
    is sliced before any copy of the whole value is made.
    """
    if isinstance(value, str):
        return str.__getitem__(value, slice(0, limit))
    try:
        return str(value)[:limit]
    except Exception:
        return f"<{type(value).__name__}>"[:limit]


def _safe_log(value) -> str:
    """One log line: caller/provider text must not forge extra lines."""
    # Slice before cleaning so a multi-megabyte message is not walked
    # whole just to keep 200 chars.
    text = _safe_text(value, 1000)
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text)
    return cleaned[:200]


def _parse_retry_after(raw) -> float | None:
    """One Retry-After value as plain seconds, or None if not a valid hint.

    Stored values are read through the base class: a subclass __str__
    can report "0" over a stored 86400 and turn a stated limit into an
    immediate retry, so hooks are never consulted.  An overflowing
    numeric hint is a very long wait (inf, which the budget check turns
    into an honest raise), never no hint.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    if isinstance(raw, str):
        if str.__len__(raw) > 128:
            return None  # a real Retry-After is short; do not parse megabytes
        text = str.strip(str.__getitem__(raw, slice(0, 128)))
    elif isinstance(raw, int):
        value = int.__int__(raw)
        if value < 0:
            return None
        return float(value) if value <= 10**12 else math.inf
    else:
        value = float.__float__(raw)
        if math.isnan(value) or value < 0:
            return None
        return value  # inf stays inf: budget check raises honestly
    try:
        value = float(text)
    except (TypeError, ValueError):
        value = math.nan
    if value >= 0:
        return value  # finite, or inf from an overflowing literal
    # HTTP-date form: "Retry-After: Wed, 21 Oct 2026 07:28:00 GMT"
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        when = None
    if when is not None:
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    return None


def _provider_hint_seconds(error: BaseException) -> float | None:
    """Seconds the provider asked us to wait, if it said so anywhere we trust."""
    # Retry-After header beats parsing prose. Every attribute access is
    # guarded: a hostile/odd error object must not mask the rate limit
    # with its own exception.
    try:
        headers = getattr(getattr(error, "response", None), "headers", None)
    except Exception:
        headers = None
    if headers is not None:
        # Both case spellings are read and the larger valid hint wins:
        # duplicates are ambiguous, and retrying on the smaller one would
        # hammer a limit the provider may have just stated.  A dict is
        # read through the base class so a subclass get() cannot forge a
        # small hint over a stored large one; other mappings (httpx
        # Headers) go through their own get() with exact-type checks on
        # the value below.
        hints = []
        for key in ("retry-after", "Retry-After"):
            try:
                if isinstance(headers, dict):
                    raw = dict.get(headers, key)
                else:
                    raw = headers.get(key)
            except Exception:
                raw = None
            parsed = _parse_retry_after(raw)
            if parsed is not None:
                hints.append(parsed)
        if hints:
            return max(hints)
    # Bounded, hostile-safe scan: __str__ raising must not mask the rate
    # limit, and a hint buried past the scan window simply falls back to
    # ordinary backoff instead of walking an unbounded message.
    match = _HINT_SEGMENT_RE.search(_safe_text(error, _HINT_SCAN_CHARS))
    if not match:
        return None
    parts = _HINT_PART_RE.findall(match.group(1))
    if not parts:
        return None
    total = sum(float(value) * _UNIT_SECONDS[unit.lower()] for value, unit in parts)
    # An overflowing hint ("try again in 999...m") is a very long wait,
    # not no hint: returning None would retry early and hammer the limit.
    # inf makes the budget check raise the original error immediately.
    return total


def _validate(max_attempts: int, base_sleep: float, max_sleep: float,
              max_total_sleep: float) -> tuple[int, float, float, float]:
    """Exact plain bounds, normalised for the loop's comparisons.

    Subclasses are refused, not coerced: an int/float subclass with a
    lying __le__/__lt__ otherwise forges the attempt ceiling and the
    sleep-budget comparison, and a huge exact int must be a ValueError
    here, not an OverflowError from math.isfinite masking the contract.
    """
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1")
    normalised = []
    for name, value in (("base_sleep", base_sleep), ("max_sleep", max_sleep),
                        ("max_total_sleep", max_total_sleep)):
        if type(value) not in (int, float) or value <= 0 \
                or (type(value) is int and value > 10**12) \
                or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number > 0")
        normalised.append(float(value))
    return max_attempts, normalised[0], normalised[1], normalised[2]


async def with_rate_limit_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    op_name: str,
    request_id: str | None = None,
    max_attempts: int = 12,
    base_sleep: float = 2.0,
    max_sleep: float = 30.0,
    max_total_sleep: float = 90.0,
    on_rate_limit: Callable[[float, int], object] | None = None,
) -> T:
    """Run a repeat-safe async operation, retrying only rate-limit errors.

    Raises the original rate-limit error when attempts are exhausted or when
    the next wait would exceed ``max_total_sleep`` (including a provider hint
    longer than the remaining budget) instead of sleeping past the budget.
    """
    max_attempts, base_sleep, max_sleep, max_total_sleep = _validate(
        max_attempts, base_sleep, max_sleep, max_total_sleep)
    # Caller bounds are honoured up to hard ceilings, never beyond them.
    max_attempts = min(max_attempts, MAX_ATTEMPTS_CEILING)
    attempt = 1
    slept = 0.0
    op_name = _safe_log(op_name)
    req_tag = f" [req_id={_safe_log(request_id)}]" if request_id is not None else ""

    while True:
        try:
            return await operation()
        except _RATE_LIMIT_ERRORS as e:
            if attempt >= max_attempts:
                logger.error(
                    "[%s]%s Rate limit exceeded, max attempts (%s) reached. Error: %s",
                    op_name, req_tag, max_attempts, _safe_log(e))
                raise

            hint = _provider_hint_seconds(e)
            if hint is not None:
                # Small buffer so we do not retry on the exact boundary.
                sleep_s = hint + 0.5
            else:
                try:
                    # ldexp, not base * 2**n: the int power overflows to
                    # OverflowError at large attempts, masking the limit.
                    sleep_s = min(math.ldexp(base_sleep, attempt - 1), max_sleep)
                except OverflowError:
                    sleep_s = max_sleep
            if math.isfinite(sleep_s):
                sleep_s += sleep_s * 0.1 * random.random()
                if hint is None:
                    # Jitter must not push a backoff sleep past max_sleep.
                    sleep_s = min(sleep_s, max_sleep)
                # Floor: near-zero sleeps would never spend the total
                # budget and would hammer the provider in a tight loop.
                sleep_s = max(sleep_s, MIN_SLEEP_SECONDS)

            if slept + sleep_s > max_total_sleep:
                logger.error(
                    "[%s]%s Rate limit wait %.2fs exceeds remaining sleep budget "
                    "%.2fs (attempt %s/%s); not sleeping. Error: %s",
                    op_name, req_tag, sleep_s, max_total_sleep - slept,
                    attempt, max_attempts, _safe_log(e))
                raise

            logger.warning(
                "[%s]%s Rate limit hit (attempt %s/%s). Sleeping %.2fs. Error: %s",
                op_name, req_tag, attempt, max_attempts, sleep_s, _safe_log(e))
            wait_started = time.monotonic()
            if on_rate_limit:
                try:
                    result = on_rate_limit(sleep_s, attempt)
                    if inspect.isawaitable(result):
                        # A hung notification callback must not block the
                        # retry (and the fast answer behind it) forever;
                        # its time already counts toward the sleep budget.
                        callback_budget = max(
                            0.0,
                            min(MAX_CALLBACK_SECONDS, max_total_sleep - slept),
                        )
                        await asyncio.wait_for(result, timeout=callback_budget)
                except Exception as cb_err:  # callback must not mask the limit
                    logger.error("[%s]%s Error in on_rate_limit callback: %s",
                                 op_name, req_tag, _safe_log(cb_err))
            await asyncio.sleep(sleep_s)
            # Callback time is waiting time too; it counts to the budget.
            slept += max(sleep_s, time.monotonic() - wait_started)
            attempt += 1
