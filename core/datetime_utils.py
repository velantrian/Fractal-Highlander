"""
Утилиты для работы с datetime в проекте.
Нормализация различных типов datetime из разных источников.
"""

from datetime import date, datetime, time, timezone
from typing import Optional, Any
import logging
import math
import re

# fromisoformat silently truncates fractional seconds beyond 6 digits;
# attesting a moment with dropped precision is a quiet rewrite.
_OVERPRECISE_FRACTION = re.compile(r"[T ]\d{2}:\d{2}:\d{2}\.\d{7,}")

logger = logging.getLogger(__name__)

# Longest honest ISO timestamp is ~35 chars; anything far beyond that is
# noise, not a date. Cap before parsing/logging so a hostile or corrupted
# value cannot make us scan (or log) megabytes.
_MAX_DT_STRING = 128


def _describe(value: Any) -> str:
    """Log-safe description: type and size only, never the raw value.

    Raw values in log lines allowed log forging (embedded newlines mint
    fake log records) and unbounded log growth.
    """
    if isinstance(value, str):
        # str.__len__, not len(): a subclass may lie about its size.
        return f"str(len={str.__len__(value)})"
    return type(value).__name__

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
    if value is None or _depth > 4:
        # Depth cap: a to_native() that mints a fresh wrapper each call
        # must not recurse forever.
        return None

    # bool — подкласс int: True молча становился epoch+1s, это не timestamp
    if isinstance(value, bool):
        logger.warning("Refusing bool as datetime")
        return None

    # Уже правильный datetime
    if isinstance(value, datetime):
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
            if plain.utcoffset() is None:
                # Naive datetime (или tzinfo без offset) - предполагаем UTC
                return plain.replace(tzinfo=timezone.utc)
            # Уже timezone-aware - конвертируем в UTC
            return plain.astimezone(timezone.utc)
        except Exception:
            # Момент вне представимого диапазона UTC (min/max с offset) или
            # враждебный tzinfo: честный None, а не исключение наружу.
            logger.warning("Datetime cannot be represented in UTC")
            return None

    # Neo4j temporal types
    try:
        to_native = getattr(value, 'to_native', None)
    except Exception:
        logger.warning("Temporal wrapper attribute access failed: %s",
                       _describe(value))
        return None
    if callable(to_native):
        try:
            # Neo4j DateTime.to_native() -> datetime, Date -> date.
            native = to_native()
        except Exception as e:
            logger.warning(
                "Failed to convert Neo4j temporal %s to native: %s",
                _describe(value), type(e).__name__)
            return None
        if native is value:
            logger.warning("Neo4j temporal to_native returned itself")
            return None
        # Whatever it claims to be, it goes through the same gate; an
        # unsupported native type is an honest None, not a fallthrough
        # that later logs the wrapper as an unknown type.
        return normalize_dt(native, _depth + 1)

    # Чистая дата (не datetime): полночь UTC, день известен честно
    if isinstance(value, date):
        return datetime.combine(value, time.min, tzinfo=timezone.utc)

    # ISO string
    if isinstance(value, str):
        # Plain-str rebuild via base-class slice: a subclass overriding
        # __len__/strip() must not smuggle a forged timestamp past the
        # cap or replace garbage with a date it never contained.
        if str.__len__(value) > _MAX_DT_STRING:
            logger.warning("Refusing overlong datetime %s", _describe(value))
            return None
        value = str.strip(str.__getitem__(value, slice(None)))
        if not value:
            return None
        if _OVERPRECISE_FRACTION.search(value):
            logger.warning("Refusing overprecise fractional seconds")
            return None
        try:
            # Пробуем разные форматы
            for fmt in [
                "%Y-%m-%dT%H:%M:%S.%f%z",  # 2023-12-01T12:00:00.123456+00:00
                "%Y-%m-%dT%H:%M:%S%z",     # 2023-12-01T12:00:00+00:00
                "%Y-%m-%dT%H:%M:%S.%f",    # 2023-12-01T12:00:00.123456 (naive)
                "%Y-%m-%dT%H:%M:%S",       # 2023-12-01T12:00:00 (naive)
                "%Y-%m-%d %H:%M:%S.%f%z",  # 2023-12-01 12:00:00.123456+00:00
                "%Y-%m-%d %H:%M:%S%z",     # 2023-12-01 12:00:00+00:00
                "%Y-%m-%d %H:%M:%S.%f",    # 2023-12-01 12:00:00.123456 (naive)
                "%Y-%m-%d %H:%M:%S",       # 2023-12-01 12:00:00 (naive)
            ]:
                try:
                    dt = datetime.strptime(value, fmt)
                    return normalize_dt(dt)
                except ValueError:
                    continue

            # Если ничего не подошло, пробуем fromisoformat.
            # Z/z только как суффикс: внутри строки fromisoformat принял бы
            # его как произвольный разделитель даты и времени.
            if any(char in value[:-1] for char in ('Z', 'z')):
                return None
            iso = value[:-1] + '+00:00' if value[-1:] in ('Z', 'z') else value
            try:
                dt = datetime.fromisoformat(iso)
                return normalize_dt(dt)
            except ValueError:
                pass

        except Exception as e:
            logger.warning("Failed to parse datetime %s: %s",
                           _describe(value), type(e).__name__)
        # A string that matched nothing is simply not a datetime; do not
        # fall through to the unknown-type log with the raw value.
        return None

    # Timestamp (число секунд). Миллисекунды не угадываем: вне диапазона
    # секунд честный None лучше, чем выдуманная дата (повтор ≠ доказательство).
    if isinstance(value, (int, float)):
        # Exact numeric value via base class: an int/float subclass
        # overriding __float__/__int__ must not attest epoch for a
        # different stored timestamp.
        value = float.__float__(value) if isinstance(value, float) \
            else int.__int__(value)
        if isinstance(value, float) and not math.isfinite(value):
            logger.warning("Refusing non-finite timestamp")
            return None
        try:
            dt = datetime.fromtimestamp(value, tz=timezone.utc)
            return dt
        except (ValueError, OSError, OverflowError) as e:
            logger.warning("Failed to convert timestamp: %s", type(e).__name__)
            return None

    # Неизвестный тип
    logger.warning("Unknown datetime type: %s", _describe(value))
    return None

def dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    """
    Конвертация datetime в ISO строку для JSON API.

    Возвращает: ISO 8601 строку или None
    """
    if dt is None:
        return None

    if not isinstance(dt, datetime):
        logger.warning("dt_to_iso received non-datetime: %s", _describe(dt))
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
        Количество дней (float), всегда >= 0
    """
    if now is None:
        now = datetime.now(timezone.utc)
    else:
        # Naive now раньше падал TypeError на вычитании; трактуем как UTC,
        # как и naive created_at в normalize_dt.
        normalized_now = normalize_dt(now)
        if normalized_now is None:
            return 0.0
        now = normalized_now

    normalized_created = normalize_dt(created_at)
    if normalized_created is None:
        return 0.0

    try:
        delta = now - normalized_created
        days = delta.total_seconds() / (24 * 60 * 60)
        return max(0.0, days)  # Не отрицательные значения
    except (ValueError, OverflowError) as e:
        logger.warning("Failed to calculate recency: %s", type(e).__name__)
        return 0.0