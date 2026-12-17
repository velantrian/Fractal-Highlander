"""core/types hostile tzinfo: foreign utcoffset() must never run.

Probed 2026-12-17 (HOLES=8/17): CacheEntry/EmbeddingCacheEntry
is_expired compared/subtracted datetimes carrying a foreign tzinfo,
so its utcoffset() raised KeyboardInterrupt/SystemExit/custom
BaseException verbatim with its message, a +100-year offset crashed
the compare, and ConversationMessage stored the hostile tzinfo for
every later isoformat()/timestamp() to trip over. The embeddings
twin already whitelists timezone/ZoneInfo and fails closed; types
now mirrors it: expiry reads expired, the message carrier refuses
at construction. Honest UTC/fixed-offset/ZoneInfo/naive unchanged.
"""
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import pytest

from core.types import CacheEntry, ConversationMessage, EmbeddingCacheEntry

SECRET = "SECRET-TZ"


class _Boom(tzinfo):
    def __init__(self, exc):
        self.exc = exc

    def utcoffset(self, dt):
        raise self.exc

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return "X"


class _Liar(tzinfo):
    def utcoffset(self, dt):
        return timedelta(days=36500)

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return "X"


class _Shifting(tzinfo):
    def __init__(self):
        self.calls = 0

    def utcoffset(self, dt):
        self.calls += 1
        return timedelta(0) if self.calls == 1 else timedelta(hours=23)

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return "X"


class _ZoneInfoSubclass(ZoneInfo):
    # timezone itself refuses subclassing; ZoneInfo does not, so the
    # whitelist must be exact-type, not isinstance.
    def utcoffset(self, dt):
        raise KeyboardInterrupt(SECRET)


_NOW = datetime.now(timezone.utc)
_BOOMS = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    type("CustomBase", (BaseException,), {})(SECRET),
]


@pytest.mark.parametrize("exc", _BOOMS, ids=lambda e: type(e).__name__)
def test_cache_entry_hostile_tzinfo_expires_closed(exc):
    entry = CacheEntry(1, _NOW.replace(tzinfo=_Boom(exc)))
    assert entry.is_expired(1) is True


@pytest.mark.parametrize("exc", _BOOMS, ids=lambda e: type(e).__name__)
def test_embedding_cache_entry_hostile_tzinfo_expires_closed(exc):
    entry = EmbeddingCacheEntry([0.1], _NOW.replace(tzinfo=_Boom(exc)))
    assert entry.is_expired(1) is True


def test_cache_entry_lying_and_shifting_offsets_expire_closed():
    assert CacheEntry(1, _NOW.replace(tzinfo=_Liar())).is_expired(1) is True
    assert CacheEntry(1, _NOW.replace(tzinfo=_Shifting())).is_expired(1) is True


def test_cache_entry_zoneinfo_subclass_is_foreign():
    tz = _ZoneInfoSubclass('Europe/Berlin')
    assert CacheEntry(1, _NOW.replace(tzinfo=tz)).is_expired(1) is True


def test_mutated_created_at_hostile_tzinfo_expires_closed():
    entry = CacheEntry(1, _NOW)
    entry.created_at = _NOW.replace(tzinfo=_Boom(KeyboardInterrupt(SECRET)))
    assert entry.is_expired(1) is True


@pytest.mark.parametrize("exc", _BOOMS, ids=lambda e: type(e).__name__)
def test_conversation_message_hostile_tzinfo_refused_cleanly(exc):
    with pytest.raises(TypeError) as caught:
        ConversationMessage("user", "hi", _NOW.replace(tzinfo=_Boom(exc)))
    assert SECRET not in str(caught.value)


def test_conversation_message_zoneinfo_subclass_refused():
    with pytest.raises(TypeError):
        ConversationMessage(
            "user", "hi", _NOW.replace(tzinfo=_ZoneInfoSubclass('Europe/Berlin')))


def test_honest_tzinfo_unchanged():
    assert CacheEntry(1, _NOW).is_expired(1) is False
    assert CacheEntry(1, _NOW - timedelta(hours=2)).is_expired(1) is True
    fixed = _NOW.astimezone(timezone(timedelta(hours=3)))
    assert CacheEntry(1, fixed).is_expired(1) is False
    berlin = _NOW.astimezone(ZoneInfo("Europe/Berlin"))
    assert CacheEntry(1, berlin).is_expired(1) is False
    assert CacheEntry(1, _NOW.replace(tzinfo=None)).is_expired(1) is False
    assert CacheEntry(1, _NOW + timedelta(hours=1)).is_expired(1) is True
    msg = ConversationMessage("user", "hi", berlin)
    assert str(msg.timestamp.tzinfo) == "Europe/Berlin"
    naive = ConversationMessage("user", "hi", _NOW.replace(tzinfo=None))
    assert naive.timestamp.tzinfo is timezone.utc
