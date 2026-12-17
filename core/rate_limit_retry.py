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
from itertools import islice
import logging
import math
import random
import re
import time
import types
import unicodedata
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Awaitable, Callable, TypeVar

import openai
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError
from core.driver_bounds import bounded_await
from core.text_utils import MC_VIRAMA_GLYPHS
from core.text_utils import redact_credential_text, safe_type_name

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RATE_LIMIT_ERRORS = (openai.RateLimitError, GraphitiRateLimitError)

# "Please try again in 500ms" / "in 1.5s" / "in 6m0s" / "in 2 minutes".
# Units are matched longest-first so "500ms" is milliseconds, never 500 minutes.
# Only a contiguous run of number+unit pairs right after the prefix counts:
# summing every duration in the rest of the message ("try again in 5s. Your
# quota resets in 2 hours" -> 7205s) refused an honest short retry.
# \s+ between words: a provider message with double spaces
# ("try  again in 3600s") made the stated limit unreadable and
# the retry hammered it early (2026-12-16 probe).
# "retry after" / "try again after" / "wait ... before retrying" state
# the same limit as "try again in"; a colon or an approximator ("in
# about 3600 seconds") between prefix and duration must not make the
# stated limit unreadable either (2026-12-16 probe).  Reading these
# only lengthens the wait, and the duration must still directly follow.
# Label spellings state the same limit in an error body ("Retry-After:
# 3600", '{"retry_after": 3600}', '"retryDelay": "3600s"' -- Google
# RetryInfo, "retryAfterSeconds: 3600"): unread, they fell back to the
# ~2s backoff and retried far earlier than stated (2026-12-16 probe).
# A "-ms"/"Milliseconds" label suffix marks a bare number as
# milliseconds, exactly as the retry-after-ms header does.
_HINT_PREFIX_RE = re.compile(
    r"\b(?:try\s+again\s+(?:in|after)|retry\s+(?:in|after)|wait"
    r"|(?P<label>retry\s*[-_ ]?\s*(?:after|delay|in|at)"
    r"|reset\s*[-_ ]?\s*at)"
    r"(?:\s*[-_ ]?\s*(?:seconds|(?P<ms>ms|milliseconds)))?)"
    r"(?=[\s:=\"'])\s*[\"']?\s*[:=]?\s*[\"']?\s*"
    r"(?:(?:about|approximately|approx\.?|around|~)\s*)?",
    re.IGNORECASE)
# A label may state the moment instead of a wait ("Retry-After: Wed,
# 21 Oct 2099 07:28:00 GMT", "retry_at: 2099-10-21T07:28:00Z"): the
# HTTP-date goes through _parse_retry_after (same zone rules as the
# header), an ISO moment with no offset states no zone -> inf, never
# an invented UTC.  Only under a label: prose "try again in <date>"
# is not a stated wait.
_LABEL_DATE_RE = re.compile(
    r"\s*(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s*\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\s+"
    r"\d{2}:\d{2}:\d{2}(?:\s+[A-Za-z]{1,5}|\s*[+-]\d{4})?"
    r"|\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE)
# Bare/colon value directly after a prefix: "try again in 3600" (bare
# seconds, the HTTP convention), "in 01:30" (mm:ss) / "in 1:00:00"
# (hh:mm:ss).  A date ("in 2026-12-16"), a version-like "1.5.2" and a
# number glued to or followed by a word ("in 2 months" -- the duration
# run already refused that unit, so the bare 2 must not attest 2s)
# state no wait and stay unread; a sentence period or a JSON comma
# after the number is fine.
_BARE_HINT_RE = re.compile(
    r"\s*(?:(\d{1,9}):([0-5]\d)(?::([0-5]\d))?(?![\d:])"
    r"|(\d{1,3}(?:[,_]\d{3})+(?:\.\d+)?"
    r"|\d+(?:\.\d+|,\d{1,2}(?!\d))?|\.\d+)"
    r"(?![a-zA-Z0-9_]|\.\d|-\d|,\d|:\d|\s+[a-zA-Z]))")
# Thousands-grouped spelling ("3,600", "1,000,000", "3_600"): groups of
# exactly three after a 1-3 digit head, so a decimal comma ("1,5")
# never matches it.
_GROUPED_NUMBER_RE = re.compile(r"\d{1,3}(?:[,_]\d{3})+(?:\.\d+)?")
_HINT_PART_RE = re.compile(
    # "1.5.2s" is garbage, not 5.2s.  A decimal comma ("1,5s", German
    # providers) counts with 1-2 fraction digits only: "1,500ms" is a
    # thousands separator spelling, and reading it as 1.5ms would retry
    # a stated limit almost immediately.  The grouped alternative comes
    # first so "3,600 seconds" is 3600s, not an unreadable hint.
    r"\s*(\d{1,3}(?:[,_]\d{3})+(?:\.\d+)?"
    r"|\d+(?:\.\d+|,\d{1,2}(?!\d))?|\.\d+)\s*"
    r"(milliseconds|millisecond|ms|sekunden|sekunde|stunden|stunde|"
    r"hours|hour|hrs|hr|h|minuten|minutes|minute|mins|min|"
    r"seconds|second|secs|sec|m|s)"
    r"(?![a-zA-Z])",  # digit may follow ("6m0s"); a letter may not ("2 months")
    re.IGNORECASE,
)
# "5s and6s" states 11s; requiring whitespace after "and" read only 5s
# and retried early.  A digit may follow "and", a letter may not
# ("5s android" is not a duration run).
_HINT_SEPARATOR_RE = re.compile(
    r"\s*(?:,\s*)?(?:and(?=\s|\d)\s*)?", re.IGNORECASE)
_MAX_HINT_PARTS = 8
_MAX_HEADER_KEYS_SCAN = 512
_UNIT_SECONDS = {"ms": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
                 "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
                 "sekunde": 1.0, "sekunden": 1.0,
                 "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
                 "minuten": 60.0,
                 "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
                 "stunde": 3600.0, "stunden": 3600.0}

# Invisible glyphs (blank renderers, private use, noncharacters, Mc
# viramas, variation selectors): an invisible inside "try again in
# 5<blank>s", a "retry-after<blank>" header name or its value made the
# stated limit unreadable, so the retry went early and hammered the
# provider; in a log line the same glyphs minted an invisible twin
# op_name. Strip them before scanning/logging, never fold a visible
# character. Same blank/virama sets as core.read_receipts.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank + null notehead (2026-12-16 probe).
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) survived stripping inside "retry-after"+Mn.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp"}
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
    )


def _strip_invisible(text: str) -> str:
    return "".join(ch for ch in text if not _is_invisible(ch))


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
    # A provider error's message is its single str arg: slice the stored
    # text through the base class instead of str(value) building a
    # multi-megabyte copy only to keep the first `limit` chars.
    if isinstance(value, BaseException):
        try:
            args = BaseException.__getattribute__(value, "args")
        except Exception:
            args = ()
        if type(args) is tuple:
            # Stored str args only, each sliced through the base class;
            # a custom __str__ is never consulted (it can build a
            # multi-megabyte string, or hang, before any slice).
            pieces = []
            used = 0
            for arg in args[:8]:
                if isinstance(arg, str) and used < limit:
                    piece = str.__getitem__(arg, slice(0, limit - used))
                    pieces.append(piece)
                    used += len(piece) + 1
            if pieces:
                return " ".join(pieces)[:limit]
        return f"<{safe_type_name(value)}>"[:limit]
    # Exact scalars render bounded; anything else is refused by type
    # name instead of calling a hostile __str__ that materialises a
    # huge string whole only for us to keep the first `limit` chars
    # (2026-12-16 probe: 5,000,000 chars built, 200 kept).  op_name /
    # request_id are strings by contract, so nothing honest is lost.
    if type(value) is int:
        if value.bit_length() > (limit + 1) * 4:
            return "<int>"[:limit]
        return str(value)[:limit]
    if type(value) in (float, bool) or value is None:
        return repr(value)[:limit]
    if type(value) is bytes:
        return value[:limit].decode("utf-8", "replace")
    return f"<{safe_type_name(value)}>"[:limit]


# Standalone credential shapes in caller-supplied log material
# (op_name/request_id): the value never reaches the log. Provider and
# callback errors are logged by type only below, so this is defence
# in depth for the remaining free-text fields, not the sole barrier
# (no core -> experience import for the full redactor). Keyword
# assignments go through the central redact_credential_text first
# (probe 2026-12-17: the local keyword regex leaked URI passwords,
# quoted/multi-word passphrases, JSON values, client_secret /
# private_key / pwd / passphrase, fullwidth-colon and homoglyph
# keys, multi-cookie tails, and over-redacted honest neighbours
# "secretary:" / "token_count:"); this pattern only keeps the
# standalone shapes the central pass bounds more strictly (short
# JWT segments) plus the scheme/key shapes as a second pass.
_SECRET_LOG_RE = re.compile(
    r"(?i)\bBearer\s+\S+"
    r"|\bBasic\s+[A-Za-z0-9+/=]{8,}"
    r"|\bsk-[A-Za-z0-9_-]{8,}"
    # Standalone credential shapes (2026-12-16 probe leaked all of
    # these): Stripe-style keys, GitHub tokens, AWS access key ids,
    # JWTs.
    r"|\b[srp]k_(?:live|test)_[A-Za-z0-9]{8,}"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")


def _safe_log(value) -> str:
    """One log line: caller/provider text must not forge extra lines
    or carry secret material into the log."""
    # An exception's raw text is provider-controlled and carried
    # "api_key=..." verbatim into the log; type only, as embeddings
    # already logs (hint parsing reads the message separately).
    if isinstance(value, BaseException):
        return safe_type_name(value)
    # Slice before cleaning so a multi-megabyte message is not walked
    # whole just to keep 200 chars. Invisibles are dropped, not
    # blanked, so "api_key=<blank>secret" cannot split the pattern.
    text = _strip_invisible(_safe_text(value, 1000))
    cleaned = "".join(
        ch if ch.isprintable() else " " for ch in text)
    cleaned = redact_credential_text(cleaned).replace(
        "[redacted]", "[REDACTED]")
    cleaned = _SECRET_LOG_RE.sub("[REDACTED]", cleaned)
    return cleaned[:200]


def _duration_run(text: str, pos: int) -> tuple[float, int, int]:
    """Sum a contiguous number+unit run at ``pos``: (seconds, parts, end)."""
    total = 0.0
    parts = 0
    while parts < _MAX_HINT_PARTS:
        part = _HINT_PART_RE.match(text, pos)
        if not part:
            break
        # casefold, not lower: IGNORECASE matches long s (U+017F)
        # for "s", but "ſ".lower() stays "ſ" and the lookup raised
        # KeyError, masking the rate limit; casefold folds it to "s".
        # IGNORECASE likewise matches Turkish dotless ı (U+0131) and
        # dotted İ (U+0130) for "i", which casefold does not fold to
        # "i" ("5 mın" raised KeyError, 2026-12-16 probe): map them
        # explicitly, and never let an unknown unit mask the limit.
        number = part.group(1)
        if _GROUPED_NUMBER_RE.fullmatch(number):
            number = number.replace(",", "").replace("_", "")
        else:
            number = number.replace(",", ".")  # decimal comma
        unit = part.group(2).casefold().replace("ı", "i") \
            .replace("i̇", "i")
        unit_seconds = _UNIT_SECONDS.get(unit)
        if unit_seconds is None:
            # Unreadable stated unit: inf with parts over the cap, the
            # same honest signal as an over-long run (never KeyError).
            return math.inf, _MAX_HINT_PARTS + 1, pos
        total += float(number) * unit_seconds
        parts += 1
        pos = part.end()
        separator = _HINT_SEPARATOR_RE.match(text, pos)
        if separator:
            pos = separator.end()
    if parts == _MAX_HINT_PARTS and _HINT_PART_RE.match(text, pos):
        # A ninth contiguous part states more than the cap summed;
        # silently truncating retried earlier than stated.  inf is
        # the honest reading (budget check raises), as with an
        # overflowing numeric hint.  parts > cap signals the caller.
        return math.inf, parts + 1, pos
    return total, parts, pos


def _parse_retry_after(raw, *, _milliseconds: bool = False,
                       _depth: int = 0) -> float | None:
    """One Retry-After value as plain seconds, or None if not a valid hint.

    Stored values are read through the base class: a subclass __str__
    can report "0" over a stored 86400 and turn a stated limit into an
    immediate retry, so hooks are never consulted.  An overflowing
    numeric hint is a very long wait (inf, which the budget check turns
    into an honest raise), never no hint.  Duration spellings
    ("3600s", "6m0s") are honest stated limits too: reading them only
    lengthens the wait, while ignoring them retried early.  Bytes
    values stay invalid by the established contract (a real header
    value is str; bytes is an odd/hostile stack, not a stated limit).

    ``_milliseconds`` (the retry-after-ms header): only a *bare* number
    is milliseconds.  A duration ("60000ms", "60s") or an HTTP-date
    under that name already states seconds once read; dividing again
    retried a stated 60s limit after 0.06s (2026-12-16 probe).

    A list/tuple value (a stack that kept duplicate headers apart) and
    a comma-joined value ("3600, 7200", proxies merging duplicates)
    state several limits: the larger wins, as with duplicate keys.
    """
    if isinstance(raw, (list, tuple)):
        if _depth:
            return None  # one level only; nested lists are not headers
        base = list if isinstance(raw, list) else tuple
        try:
            count = base.__len__(raw)
            items = base.__getitem__(raw, slice(0, 16))
        except Exception:
            return None  # __class__ spoof: no stored items behind it
        if count > 16:
            # More stated limits than the bounded scan reads: inf, not
            # a silently truncated smaller wait (cf. >8-part runs).
            return math.inf
        hints = [parsed for parsed in (
            _parse_retry_after(item, _milliseconds=_milliseconds,
                               _depth=_depth + 1) for item in items)
            if parsed is not None]
        return max(hints) if hints else None
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    if isinstance(raw, str):
        try:
            if str.__len__(raw) > 2048:
                # Beyond the bounded scan a stated limit may hide;
                # inf (honest raise), not silence (2026-12-16 probe).
                return math.inf
            text = str.__getitem__(raw, slice(0, 2048))
        except Exception:
            return None  # __class__ spoof of str
        # Invisibles and combining marks (Mn/Me, and Mc vowel signs
        # like U+093E inside "3600<Mc>s") are dropped: they state no
        # part of a number, unit or month name, and keeping one made
        # the stated limit unreadable.  The 128 cap applies to the
        # cleaned value, not the raw one: padding a stated 3600 past
        # 128 raw chars read as no hint and retried early.
        text = "".join(
            ch for ch in _strip_invisible(text)
            if unicodedata.category(ch) not in {"Mn", "Me", "Mc"}).strip()
        if len(text) > 128:
            return math.inf
    elif isinstance(raw, int):
        try:
            value = int.__int__(raw)
        except Exception:
            return None
        if value < 0:
            return None
        seconds = float(value) if value <= 10**12 else math.inf
        return seconds / 1000.0 if _milliseconds else seconds
    else:
        try:
            value = float.__float__(raw)
        except Exception:
            return None
        if math.isnan(value) or value < 0:
            return None
        # inf stays inf: budget check raises honestly.
        return value / 1000.0 if _milliseconds else value
    try:
        value = float(text)
    except (TypeError, ValueError):
        value = math.nan
    if value >= 0:
        # Bare number: seconds, or milliseconds under retry-after-ms.
        # Finite, or inf from an overflowing literal.
        return value / 1000.0 if _milliseconds else value
    if _GROUPED_NUMBER_RE.fullmatch(text):
        # Bare thousands-grouped number ("3,600"): float() refuses the
        # comma, and splitting it as duplicates would read 600.
        value = float(text.replace(",", "").replace("_", ""))
        return value / 1000.0 if _milliseconds else value
    # Duration form: "3600s" / "60 seconds" / "6m0s" as the whole value.
    # Already seconds: never divided, even under retry-after-ms.
    total, parts, end = _duration_run(text, 0)
    if parts > _MAX_HINT_PARTS:
        return math.inf  # stated run longer than the cap: not None
    if parts and text[end:].strip() in ("", "."):
        return total
    # HTTP-date form: "Retry-After: Wed, 21 Oct 2026 07:28:00 GMT"
    # (also already seconds; tried before the comma-joined split so
    # the date's own comma is never mistaken for a duplicate join).
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        when = None
    if when is not None:
        if when.tzinfo is None:
            # parsedate_to_datetime returns aware for every zone it
            # knows (GMT/UT/UTC/Z, numeric offsets); naive means the
            # zone was missing, unknown ("-0000", RFC 5322) or garbage
            # ("XYZ", "+05:00" with a colon it silently drops).
            # Attesting that as UTC invented the moment and could
            # retry hours early; inf is the honest reading.
            return math.inf
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    if _depth == 0 and re.search(r",\s", text):
        # Comma-joined duplicates ("3600, 7200", "3,600, 7,200"): the
        # join comma carries whitespace, a thousands comma does not.
        # The larger stated limit wins; each piece converts under the
        # same header name (bare piece = ms under retry-after-ms).
        hints = [parsed for parsed in (
            _parse_retry_after(piece.strip(),
                               _milliseconds=_milliseconds,
                               _depth=_depth + 1)
            for piece in re.split(r",\s+", text)[:16])
            if parsed is not None]
        if hints:
            return max(hints)
    return None


def _header_name(key) -> str | None:
    """Normalised dict header key, or None if it cannot be one we read.

    Invisibles/combining marks are skipped wherever they sit, over a
    bounded 2048-char scan: slicing the key at 64 chars first lost
    "retry-after" behind a 60-char invisible prefix and retried the
    stated limit early (2026-12-16 probe).  The scan bails as soon as
    the visible name outgrows "retry-after-ms" or carries a character
    no such name has, so a hostile key costs at most the bound.
    """
    if isinstance(key, str):
        try:
            text = str.__getitem__(key, slice(0, 2048))
        except Exception:
            return None  # __class__ spoof of str
    elif type(key) is bytes:
        text = key[:2048].decode("ascii", "ignore")
    else:
        return None
    collected = []
    trailing_space = False
    for ch in text:
        if _is_invisible(ch) \
                or unicodedata.category(ch) in {"Mn", "Me", "Mc"}:
            continue
        if ch in " \t":
            if collected:
                trailing_space = True
            continue
        if trailing_space or not (ch.isascii()
                                  and (ch.isalnum() or ch == "-")):
            return None  # inner space / foreign char: not our header
        collected.append(ch.lower())
        if len(collected) > len("retry-after-ms"):
            return None
    return "".join(collected)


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
        # Header names are case-insensitive, and the larger valid hint
        # wins: duplicates are ambiguous, and retrying on the smaller one
        # would hammer a limit the provider may have just stated.  A plain
        # dict is scanned through the base class (bounded) so a subclass
        # get()/items() cannot forge a small hint over a stored large one
        # and spellings like "RETRY-AFTER" are not silently ignored;
        # other mappings (httpx Headers) go through their own get() with
        # exact-type checks on the value below.
        hints = []
        if isinstance(headers, dict):
            try:
                if dict.__len__(headers) > _MAX_HEADER_KEYS_SCAN:
                    # A larger stated limit may hide past the bounded
                    # scan; silently truncating hammered it early.
                    # inf, as with >16 list values / >8 duration
                    # parts (2026-12-16 probe).
                    return math.inf
                items = list(islice(dict.items(headers),
                                    _MAX_HEADER_KEYS_SCAN))
            except Exception:
                items = []
            for key, raw in items:
                name = _header_name(key)
                if name not in ("retry-after", "retry-after-ms"):
                    continue
                # retry-after-ms is the same explicit instruction in
                # milliseconds (the OpenAI SDK reads it first);
                # ignoring it retried a stated limit early.  Only a
                # bare number under that name is milliseconds, so the
                # conversion lives in the parser, per form/element.
                parsed = _parse_retry_after(
                    raw, _milliseconds=name == "retry-after-ms")
                if parsed is not None:
                    hints.append(parsed)
        else:
            for key in ("retry-after", "Retry-After", "RETRY-AFTER",
                        "retry-after-ms", "Retry-After-Ms",
                        "RETRY-AFTER-MS"):
                try:
                    raw = headers.get(key)
                except Exception:
                    raw = None
                parsed = _parse_retry_after(
                    raw, _milliseconds=key.lower().endswith("-ms"))
                if parsed is not None:
                    hints.append(parsed)
        if hints:
            return max(hints)
    # Bounded, hostile-safe scan: __str__ raising must not mask the rate
    # limit, and a hint buried past the scan window simply falls back to
    # ordinary backoff instead of walking an unbounded message.  Only the
    # contiguous duration run after the prefix is summed; a later
    # sentence's durations are not part of this hint.
    # Invisibles stripped so "try<blank>again in 5<blank>s" still states
    # its limit; line breaks become spaces so durations in a later
    # sentence stay a separate sentence, not part of the hint run.
    # Invisibles become a space, not nothing: "try<blank>again" must stay
    # two words for the prefix, and "5s<newline>window" must not fuse
    # into a non-unit. Combining marks are dropped ("5<acute>s"), Mc
    # vowel signs included: "3600<U+093E>s" stated 3600s and read as
    # no hint (2026-12-16 probe).  This scan text is never logged, so
    # dropping Mc here mangles no honest output.
    text = "".join(
        " " if _is_invisible(ch) else ch
        for ch in _safe_text(error, _HINT_SCAN_CHARS)
        if _is_invisible(ch)
        or unicodedata.category(ch) not in {"Mn", "Me", "Mc"})
    hints = []
    for prefix in _HINT_PREFIX_RE.finditer(text):
        total, parts, _end = _duration_run(text, prefix.end())
        if parts:
            # An overflowing hint ("try again in 999...m") is a very long
            # wait, not no hint: returning None would retry early and
            # hammer the limit.  inf makes the budget check raise the
            # original error immediately.
            hints.append(total)
            continue
        if prefix.group("label"):
            dated = _LABEL_DATE_RE.match(text, prefix.end())
            if dated:
                stamp = dated.group(0).strip()
                if stamp[0].isalpha():  # HTTP-date: header zone rules
                    parsed = _parse_retry_after(stamp)
                    hints.append(math.inf if parsed is None else parsed)
                elif stamp[-1:] in ("Z", "z") or re.search(
                        r"[+-]\d{2}:?\d{2}$", stamp):
                    # Central contract, not bare fromisoformat: an
                    # overflowing offset ("+00:60" carried to +01:00)
                    # or the unknown offset "-00:00" attested a retry
                    # moment up to an hour early; refused spellings
                    # fall back to inf (wait, never hammer).
                    from core.datetime_utils import normalize_dt

                    when = normalize_dt(stamp)
                    hints.append(math.inf if when is None else max(
                        0.0, (when - datetime.now(
                            timezone.utc)).total_seconds()))
                else:
                    hints.append(math.inf)  # no zone stated: not UTC
                continue
        bare = _BARE_HINT_RE.match(text, prefix.end())
        if not bare:
            continue
        if bare.group(1) is not None:
            # Colon duration already states seconds; never divided,
            # even under an "-ms" label (cf. _parse_retry_after).
            first, second, third = (int(bare.group(1)),
                                    int(bare.group(2)), bare.group(3))
            hints.append(first * 3600.0 + second * 60.0 + int(third)
                         if third is not None
                         else first * 60.0 + second)
            continue
        number = bare.group(4)
        if _GROUPED_NUMBER_RE.fullmatch(number):
            number = number.replace(",", "").replace("_", "")
        else:
            number = number.replace(",", ".")  # decimal comma
        value = float(number)  # overflowing literal -> inf, as above
        if prefix.group("ms"):
            value /= 1000.0
        hints.append(value)
    # Several explicit prefixes state several limits ("try again in
    # 5s. Retry-After: 3600"): the larger wins, as with duplicate
    # headers -- retrying on the smaller hammers the stated limit.
    # A quota-reset sentence carries no explicit prefix and stays out.
    return max(hints) if hints else None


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
            callback_elapsed = 0.0
            # `is not None`, never truthiness: a callable whose __bool__
            # raises must not mask the rate limit it was notified about.
            if on_rate_limit is not None:
                callback_started = time.monotonic()
                # A hung notification callback must not block the retry
                # (and the fast answer behind it) forever; its time
                # counts toward the sleep budget. bounded_await, not
                # wait_for(shield(...)) (2026-12-16 probe): the shield
                # already discarded a cancel-swallowing callback's
                # late return, but a self-cancelling callback escaped
                # as if the *caller* had been cancelled and killed
                # the retry before its second attempt, and a callback
                # TimeoutError was indistinguishable from budget
                # expiry. bounded_await converts both to a callback
                # error (logged below, retry proceeds); only a real
                # budget expiry is TimeoutError. A synchronous
                # callback has no await point to bound, so it runs in
                # a thread under the same budget (the abandoned
                # thread cannot be killed, but the loop and retry
                # proceed); a sync callback returning an awaitable is
                # awaited with the remaining budget.
                callback_budget = max(
                    0.0,
                    min(MAX_CALLBACK_SECONDS, max_total_sleep - slept),
                )
                deadline = callback_started + callback_budget

                async def _bounded(awaitable):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Budget already spent: attest a real expiry
                        # without starting the callback at all. Close
                        # only an exact coroutine (C-level close);
                        # cancel a future via the unbound base method
                        # so a subclass cannot forge/throw here.
                        if type(awaitable) is types.CoroutineType:
                            awaitable.close()
                        elif isinstance(awaitable, asyncio.Future):
                            try:
                                if isinstance(awaitable, asyncio.Task):
                                    asyncio.Task.cancel(awaitable)
                                else:
                                    asyncio.Future.cancel(awaitable)
                            except BaseException:
                                pass
                        raise TimeoutError("callback budget exhausted")
                    return await bounded_await(awaitable, remaining)

                try:
                    if inspect.iscoroutinefunction(on_rate_limit):
                        result = on_rate_limit(sleep_s, attempt)
                    else:
                        result = await _bounded(asyncio.to_thread(
                            on_rate_limit, sleep_s, attempt))
                    if inspect.isawaitable(result):
                        await _bounded(result)
                except TimeoutError:
                    pass  # abandoned above; retry proceeds on budget
                except asyncio.CancelledError:
                    raise  # outer cancellation is not a callback error
                except Exception as cb_err:  # callback must not mask the limit
                    logger.error("[%s]%s Error in on_rate_limit callback: %s",
                                 op_name, req_tag, _safe_log(cb_err))
                callback_elapsed = time.monotonic() - callback_started
            # Callback time is waiting time: sleeping the full sleep_s on
            # top of it overshot max_total_sleep (measured 1.5s of wait
            # under a 1.0s budget).  The total wait still reaches sleep_s,
            # so a provider hint is never retried early.
            remaining_sleep = max(0.0, sleep_s - callback_elapsed)
            if remaining_sleep > 0:
                await asyncio.sleep(remaining_sleep)
            # Callback time is waiting time too; it counts to the budget.
            slept += max(sleep_s, time.monotonic() - wait_started)
            attempt += 1
