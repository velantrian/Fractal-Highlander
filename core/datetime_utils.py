"""
Утилиты для работы с datetime в проекте.
Нормализация различных типов datetime из разных источников.
"""

from datetime import date, datetime, time, timedelta, timezone
from typing import Optional, Any
import logging
import math
import re
import sys

from core.text_utils import safe_type_name

# fromisoformat silently truncates fractional seconds beyond 6 digits
# (dot or comma, with or without seconds, basic or extended format,
# even in the UTC offset); attesting a moment with dropped precision
# is a quiet rewrite, so any 7+ digit fraction is refused.
_OVERPRECISE_FRACTION = re.compile(r"[.,]\d{7,}")

# strptime/fromisoformat silently carry overflowing offset components
# (+00:60 attests as +01:00, +00:00:99 as +00:01:39): a quiet rewrite
# of the stated moment, refused like overprecise fractions.
_OFFSET_TAIL = re.compile(
    r"[+-]\d{2}(?::?(\d{2}))?(?::?(\d{2})(?:[.,]\d+)?)?$")

# fromisoformat accepts ANY single character as the date/time separator
# ("2023-12-01X12:00", "_", NUL, DEL, ...) and str.strip() silently eats
# trailing control whitespace, so a string no reader would call a
# timestamp attested a clean moment under a twin spelling. Only the
# ISO 'T'/'t' or a plain space may separate date and time, and no
# control character may survive anywhere in the value.
_DATE_TIME_SEP = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4}-W\d{2}-\d|\d{4}W\d{3})(.)\d",
    re.DOTALL)

# A week without a weekday ("2023W52", "2023-W52") names a week, not a
# day: fromisoformat attests its Monday, inventing the day (and, with a
# time attached, the whole moment). The sibling reduced form "2023-12"
# is already refused; a week date must carry its weekday digit.
_WEEK_ONLY = re.compile(r"^(?:\d{4}-W\d{2}|\d{4}W\d{2})(?:$|[^-\d])")

# fromisoformat treats a fraction after the hour or minute as a
# fraction of a second ("12,5" -> 12:00:00.5, not 12:30; "12:00,5"
# -> +0.5s, not +30s) and silently drops any fraction in the UTC
# offset ("+00:00.5", "+00:00:00,5" and "+000000.5" all attest the
# same moment as "+00:00"). A fraction is only honest attached to
# the time's own seconds (dot or comma spelling alike).
_TIME_SECONDS_FRACTION = re.compile(
    r"(?:[Tt ]\d{2}:\d{2}:\d{2}|[Tt ]\d{6})$")
_FRACTION_START = re.compile(r"[.,]\d")

# RFC 3339 section 4.3: "-00:00" states that the local offset is
# unknown, not that it is UTC. fromisoformat silently attests it as
# +00:00, inventing the zone. Every all-zero negative spelling
# (-00, -0000, -00:00, -00:00:00, -000000) is refused; a real
# negative offset ("-00:01", "-00:00:30") still attests.
_UNKNOWN_OFFSET = re.compile(r"-00(?::?00(?::?00)?)?$")

# fromisoformat also accepts ANY single character as the separator
# before the UTC offset/Z ("12:00:00X+00:00", "12:00:00 XZ" via the
# Z rewrite, even a digit: "12:00:000+00:00" reads the third zero as
# the separator). The offset must directly follow a two-digit time
# field or fraction digits (probed 2026-12-16).
_OFFSET_SEPARATOR_TWIN = re.compile(
    r"(?:[^0-9](?:[+-]\d{2}(?::?\d{2}){0,2}|[Zz])"
    r"|:\d{3}(?:[+-]\d{2}(?::?\d{2}){0,2}|[Zz])"
    r"|[Tt ]\d{7}(?:[+-]\d{2}(?::?\d{2}){0,2}|[Zz]))$")

# A basic-format time is a digit run of exactly 2/4/6 (HH, HHMM,
# HHMMSS) after the date/time separator.  fromisoformat eats the odd
# digit of a 3/5-digit run as the separator before Z/offset
# ("T123Z" -> 12:00, "T12345Z" -> 12:34) and reads an 8+-digit run
# as seconds plus a fraction without a dot ("T12345678" ->
# 12:34:56.78, silently dropping further digits past microseconds),
# attesting a moment the string never stated (2026-12-16 probe).
_BASIC_TIME_RUN = re.compile(r"[Tt ](\d+)")


# Python 3.10's fromisoformat reads only what isoformat() writes: no basic
# format, no week date, no comma, no 1/2/4/5-digit fraction, no bare "+01".
# The same honest string must attest the same moment on every supported
# Python, so on 3.10 the spelling is expanded first. Strict grammar only:
# what it does not match goes to fromisoformat unchanged and is refused.
_ISO_SPELLING = re.compile(
    r"(?P<y>\d{4})(?:"
    r"(?P<d1>-)?(?P<m>\d{2})(?(d1)-)(?P<d>\d{2})"
    r"|(?P<d2>-)?W(?P<w>\d{2})(?(d2)-)(?P<wd>\d))"
    r"(?:[Tt ](?P<hh>\d{2})(?:(?P<c1>:)?(?P<mm>\d{2})"
    r"(?:(?(c1):)(?P<ss>\d{2})(?:[.,](?P<f>\d{1,6}))?)?)?"
    r"(?:(?P<sg>[+-])(?P<oh>\d{2})(?:(?P<c2>:)?(?P<om>\d{2})"
    r"(?:(?(c2):)(?P<os>\d{2}))?)?)?)?",
    re.ASCII)


def _expand_iso_spelling(value: str) -> str:
    match = _ISO_SPELLING.fullmatch(value)
    if match is None:
        return value
    part = match.groupdict()
    if part["w"] is not None:
        day = date.fromisocalendar(
            int(part["y"]), int(part["w"]), int(part["wd"])).isoformat()
    else:
        day = f"{part['y']}-{part['m']}-{part['d']}"
    if part["hh"] is None:
        return day
    text = (f"{day}T{part['hh']}:{part['mm'] or '00'}:{part['ss'] or '00'}"
            f".{(part['f'] or '').ljust(6, '0')}")
    if part["sg"] is not None:
        text += (f"{part['sg']}{part['oh']}:{part['om'] or '00'}"
                 f":{part['os'] or '00'}")
    return text


def _fromisoformat(value: str) -> datetime:
    if sys.version_info < (3, 11):
        value = _expand_iso_spelling(value)
    return datetime.fromisoformat(value)


def _has_bad_basic_time_run(value: str) -> bool:
    return any(len(match.group(1)) not in (2, 4, 6)
               for match in _BASIC_TIME_RUN.finditer(value))


def _has_misplaced_fraction(value: str) -> bool:
    return any(
        not _TIME_SECONDS_FRACTION.search(value[:match.start()])
        for match in _FRACTION_START.finditer(value))

logger = logging.getLogger(__name__)

def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # normalize_dt/dt_to_iso/calculate_recency_days verbatim with its
    # secret (2026-12-17 probe HOLES=20/24, incl. to_native() natives).
    # Same mirror as core.dedupe_review: sync pure classification, no
    # await point, a forged BaseException is just "not that type" --
    # the honest refusal (None / inf) each caller already documents.
    try:
        return isinstance(value, types)
    except BaseException:  # noqa: BLE001
        return False



def _safe_log(level: str, *args) -> None:
    # Logging must never mask the refusal it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException(secret) escaped verbatim from every
    # fail-closed path here (2026-12-17 probe, HOLES=21/21), turning
    # "refused -> None" into the logger's own exception. Same guard
    # as core.llm / core.authorship. Sync surface, no await point, so
    # no genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args)
    except BaseException:  # noqa: BLE001
        pass

# Longest honest ISO timestamp is ~35 chars; anything far beyond that is
# noise, not a date. Cap before parsing/logging so a hostile or corrupted
# value cannot make us scan (or log) megabytes.
_MAX_DT_STRING = 128


def _describe(value: Any) -> str:
    """Log-safe description: type and size only, never the raw value.

    Raw values in log lines allowed log forging (embedded newlines mint
    fake log records) and unbounded log growth.
    """
    if _isinstance_safe(value, str):
        # str.__len__, not len(): a subclass may lie about its size.
        # A __class__ spoof has no stored string at all: describing it
        # must not crash the fail-closed path that logs it.
        try:
            return f"str(len={str.__len__(value)})"
        except BaseException:  # noqa: BLE001 - logging helper must not raise
            return "str(spoof)"
    return safe_type_name(value)

def normalize_dt(value: Any, _depth: int = 0) -> Optional[datetime]:
    """
    Нормализация различных типов datetime в timezone-aware UTC datetime.

    Поддерживает:
    - Python datetime (naive/aware)
    - Neo4j temporal types (DateTime, etc.)
    - ISO strings
    - None

    Возвращает: timezone-aware UTC datetime или None
    """
    if value is None:
        return None
    if type(_depth) is not int or not 0 <= _depth <= 4:
        # Depth cap: a to_native() that mints a fresh wrapper each call
        # must not recurse forever. A negative/non-int depth supplied by
        # a caller must not defeat the cap (RecursionError) either.
        return None

    # bool — подкласс int: True молча становился epoch+1s, это не timestamp
    if _isinstance_safe(value, bool):
        _safe_log("warning", "Refusing bool as datetime")
        return None

    # Уже правильный datetime
    if _isinstance_safe(value, datetime):
        try:
            # Unbound base-class calls: a datetime subclass overriding
            # utcoffset()/replace()/astimezone()/isoformat() must not
            # forge a different moment than the one actually stored.
            # replace()/astimezone() keep the subclass, so rebuild a
            # plain datetime from the base-class fields first.
            plain = datetime(
                datetime.year.__get__(value), datetime.month.__get__(value),
                datetime.day.__get__(value), datetime.hour.__get__(value),
                datetime.minute.__get__(value),
                datetime.second.__get__(value),
                datetime.microsecond.__get__(value),
                tzinfo=datetime.tzinfo.__get__(value),
                fold=datetime.fold.__get__(value))
            # Capture the offset exactly once: a tzinfo whose utcoffset()
            # changes between calls must not attest a moment under an
            # offset different from the one that was checked. Rebuild a
            # plain timedelta + fixed timezone from the stored fields.
            offset = plain.utcoffset()
            if offset is None:
                if plain.tzinfo is not None:
                    # tzinfo present but offset unknown: like the string
                    # "-00:00", this states ignorance, not UTC. Only a
                    # truly naive datetime gets the documented UTC
                    # assumption (2026-12-16 probe).
                    _safe_log("warning", "Refusing datetime with unknown offset")
                    return None
                return plain.replace(tzinfo=timezone.utc)
            fixed = timezone(timedelta(
                days=timedelta.days.__get__(offset),
                seconds=timedelta.seconds.__get__(offset),
                microseconds=timedelta.microseconds.__get__(offset)))
            return plain.replace(tzinfo=fixed).astimezone(timezone.utc)
        except BaseException:  # noqa: BLE001 - sync surface, no await point
            # Момент вне представимого диапазона UTC (min/max с offset) или
            # враждебный tzinfo: честный None, а не исключение наружу.
            # utcoffset() is caller code: a tzinfo raising
            # KeyboardInterrupt/SystemExit escaped verbatim with its
            # secret-bearing message (probed 2026-12-17, 16/16 across
            # normalize_dt/dt_to_iso/calculate_recency_days). Same sync
            # conversion as memory_doctor/derived_graph; no genuine
            # cancellation is swallowed, there is no await here.
            _safe_log("warning", "Datetime cannot be represented in UTC")
            return None

    # Чистая дата (не datetime): полночь UTC, день известен честно
    if _isinstance_safe(value, date):
        try:
            plain_date = date(date.year.__get__(value),
                              date.month.__get__(value),
                              date.day.__get__(value))
        except Exception:
            # __class__ spoof: isinstance passes, no stored date behind
            # it. Fail closed like the datetime branch, never raise.
            _safe_log("warning", "Refusing date without stored value")
            return None
        return datetime.combine(plain_date, time.min, tzinfo=timezone.utc)

    # ISO string
    if _isinstance_safe(value, str):
        # Plain-str rebuild via base-class slice: a subclass overriding
        # __len__/strip() must not smuggle a forged timestamp past the
        # cap or replace garbage with a date it never contained.
        try:
            overlong = str.__len__(value) > _MAX_DT_STRING
            plain_value = None if overlong else str.strip(
                str.__getitem__(value, slice(None)), " ")
        except Exception:
            # __class__ spoof of str: no stored text to parse.
            _safe_log("warning", "Refusing datetime string without stored value")
            return None
        if overlong:
            _safe_log("warning", "Refusing overlong datetime %s", _describe(value))
            return None
        value = plain_value
        if not value:
            return None
        if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
            _safe_log("warning", "Refusing datetime with control characters")
            return None
        if _WEEK_ONLY.match(value):
            _safe_log("warning", "Refusing week date without a weekday")
            return None
        separator = _DATE_TIME_SEP.match(value)
        if separator and separator.group(1) not in ("T", "t", " "):
            _safe_log("warning", "Refusing non-ISO date/time separator")
            return None
        if value[-1:] in ("Z", "z") and not separator:
            # 'Z' states a UTC time offset; on a bare date there is no
            # time for it to offset, so "2023-12-01Z" attesting midnight
            # UTC invents both the time and the zone.
            _safe_log("warning", "Refusing Z suffix on a bare date")
            return None
        if _OVERPRECISE_FRACTION.search(value):
            _safe_log("warning", "Refusing overprecise fractional seconds")
            return None
        if _has_misplaced_fraction(value):
            _safe_log("warning", "Refusing fraction not attached to seconds")
            return None
        if _UNKNOWN_OFFSET.search(value):
            _safe_log("warning", "Refusing unknown local offset (-00:00)")
            return None
        if _OFFSET_SEPARATOR_TWIN.search(value):
            _safe_log("warning", "Refusing non-ISO separator before UTC offset")
            return None
        if _has_bad_basic_time_run(value):
            _safe_log("warning", "Refusing basic time digit run not 2/4/6")
            return None
        # ISO timestamps are an ASCII grammar. Non-ASCII decimal digits
        # (fullwidth, Devanagari, mathematical) parse to the same moment
        # under a twin spelling no other module would attest.
        if not value.isascii():
            _safe_log("warning", "Refusing non-ASCII datetime string")
            return None
        offset_tail = _OFFSET_TAIL.search(value)
        if offset_tail and any(
                part is not None and int(part) >= 60
                for part in offset_tail.groups()):
            _safe_log("warning", "Refusing overflowing UTC offset component")
            return None
        try:
            # Only fromisoformat: it covers every honest ISO spelling
            # (extended/basic, T or single space, fraction, offset).
            # A strptime loop used to run first and was lenient where
            # ISO is strict -- %m/%d/%H/%M/%S accept single digits and
            # a space in the format matches any whitespace run, so
            # "2023-1-1T1:1:1" and "2023-12-01  12:00:00" attested a
            # moment under a twin spelling while the bare "2023-1-1"
            # was refused.
            # Z/z только как суффикс: внутри строки fromisoformat принял бы
            # его как произвольный разделитель даты и времени.
            if any(char in value[:-1] for char in ('Z', 'z')):
                return None
            iso = value[:-1] + '+00:00' if value[-1:] in ('Z', 'z') else value
            try:
                dt = _fromisoformat(iso)
                return normalize_dt(dt)
            except ValueError:
                pass

        except Exception as e:
            _safe_log("warning", "Failed to parse datetime %s: %s",
                           _describe(value), safe_type_name(e))
        # A string that matched nothing is simply not a datetime; do not
        # fall through to the unknown-type log with the raw value.
        return None

    # Timestamp (число секунд). Миллисекунды не угадываем: вне диапазона
    # секунд честный None лучше, чем выдуманная дата (повтор ≠ доказательство).
    if _isinstance_safe(value, (int, float)):
        # Exact numeric value via base class: an int/float subclass
        # overriding __float__/__int__ must not attest epoch for a
        # different stored timestamp.
        try:
            value = float.__float__(value) if _isinstance_safe(value, float) \
                else int.__int__(value)
        except Exception:
            # __class__ spoof of int/float: no stored number.
            _safe_log("warning", "Refusing timestamp without stored value")
            return None
        if _isinstance_safe(value, float) and not math.isfinite(value):
            _safe_log("warning", "Refusing non-finite timestamp")
            return None
        if _isinstance_safe(value, float):
            # Mirror the string rule: stated precision beyond
            # microseconds (1700000000.1234567, 1e-07) would be
            # silently rounded by fromtimestamp -- a quiet rewrite
            # of the stated moment. repr is the shortest stated form,
            # so honest 0.1 / 1700000000.123456 still pass.
            from decimal import Decimal
            if Decimal(repr(value)).as_tuple().exponent < -6:
                _safe_log("warning", "Refusing overprecise float timestamp")
                return None
        try:
            dt = datetime.fromtimestamp(value, tz=timezone.utc)
            return dt
        except (ValueError, OSError, OverflowError) as e:
            _safe_log("warning", "Failed to convert timestamp: %s", safe_type_name(e))
            return None

    # Temporal wrappers (Neo4j/Ladybug-style) are consulted only after
    # every known stored type above: a str/int/date subclass carrying a
    # to_native() must attest its stored value, never a forged moment.
    try:
        to_native = getattr(value, 'to_native', None)
    except BaseException:  # noqa: BLE001 - sync surface, as above
        # A to_native property/descriptor raising KeyboardInterrupt/
        # SystemExit escaped verbatim with its message (2026-12-17).
        _safe_log("warning", "Temporal wrapper attribute access failed: %s",
                       _describe(value))
        return None
    if callable(to_native):
        try:
            # Neo4j DateTime.to_native() -> datetime, Date -> date.
            native = to_native()
        except BaseException as e:  # noqa: BLE001 - sync surface, as above
            _safe_log("warning", 
                "Failed to convert temporal %s to native: %s",
                _describe(value), safe_type_name(e))
            return None
        if native is value or not _isinstance_safe(native, date):
            # Only a real date/datetime may be attested; a wrapper
            # minting a timestamp string/number is not a temporal type.
            _safe_log("warning", "Temporal to_native returned non-date: %s",
                           _describe(native))
            return None
        return normalize_dt(native, _depth + 1)

    # Неизвестный тип
    _safe_log("warning", "Unknown datetime type: %s", _describe(value))
    return None

def dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    """
    Конвертация datetime в ISO строку для JSON API.

    Возвращает: ISO 8601 строку или None
    """
    if dt is None:
        return None

    if not _isinstance_safe(dt, datetime):
        _safe_log("warning", "dt_to_iso received non-datetime: %s", _describe(dt))
        return None

    # Нормализуем через normalize_dt: один и тот же момент не должен
    # выглядеть по-разному в зависимости от исходного offset, а момент
    # вне представимого диапазона UTC даёт None, а не OverflowError.
    normalized = normalize_dt(dt)
    return normalized.isoformat() if normalized is not None else None

def calculate_recency_days(created_at: Any, now: Optional[datetime] = None) -> float:
    """
    Вычисление количества дней с момента создания.

    Args:
        created_at: Время создания (любой поддерживаемый тип)
        now: Текущее время (по умолчанию datetime.now(timezone.utc))

    Returns:
        Количество дней (float) >= 0 для честного прошлого/настоящего;
        math.inf, если возраст неизвестен (невалидный вход, невалидный
        now) или created_at в будущем. Контракт сменён 2026-12-16:
        раньше мусорная/будущая дата давала 0.0 -- «только что
        созданное», fail-open для любого потребителя свежести.
        Неизвестный возраст не свежий; честное «сейчас» даёт 0.0.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif not _isinstance_safe(now, datetime):
        # `now` is annotated datetime: a timestamp number, an ISO
        # string or a bare date passed here attested a phantom
        # reference moment (recency 0.0, "just created") under a type
        # the contract never promised to read (2026-12-16 probe).
        # Unknown age is inf, as for any other invalid input.
        _safe_log("warning", "Refusing non-datetime now: %s", _describe(now))
        return math.inf
    else:
        # Naive now раньше падал TypeError на вычитании; трактуем как UTC,
        # как и naive created_at в normalize_dt.
        normalized_now = normalize_dt(now)
        if normalized_now is None:
            return math.inf
        now = normalized_now

    normalized_created = normalize_dt(created_at)
    if normalized_created is None:
        return math.inf

    try:
        delta = now - normalized_created
        days = delta.total_seconds() / (24 * 60 * 60)
        # Будущее -- не «свежее настоящего»: возраст не определён.
        return days if days >= 0 else math.inf
    except (ValueError, OverflowError) as e:
        _safe_log("warning", "Failed to calculate recency: %s", safe_type_name(e))
        return math.inf