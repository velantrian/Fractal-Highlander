"""Direct fromisoformat surfaces attested twin spellings normalize_dt refuses.

The central contract (core/datetime_utils.normalize_dt) already refuses
arbitrary date/time separators, overprecise fractions, overflowing UTC
offset components, week dates without a weekday, misplaced fractions and
the RFC 3339 unknown offset "-00:00". Six surfaces bypassed it with bare
datetime.fromisoformat, so the same stored string attested a moment on
one surface and was refused on another:

- verifier.parse_utc (supersedes ordering) accepted e.g. "+00:60",
  silently carrying it to +01:00 and shifting the moment by an hour;
- HighlanderAgent._parse_date (which source supersedes which) accepted
  every twin plus any object whose __str__ forged a timestamp;
- observer EssenceState.updated_at stored twin spellings verbatim as a
  freshness stamp;
- erasure_guard.last_erasure_at returned naive datetimes for naive
  strings, so app.py's .timestamp() gate read them as local time;
- erasure_guard.live_previous_episode_uuids validated reference_time
  leniently, then handed the twin spelling to the driver verbatim;
- embeddings cache load attested twin created_at stamps.

Every surface now goes through normalize_dt, keeping its own honest
semantics (parse_utc still requires an explicit offset; naive stamps
still mean UTC where they did; a missing cache stamp still means now).
"""
import asyncio
import json
from datetime import datetime, timezone

import pytest

import core.erasure_guard as eg
from core.embeddings import EmbeddingCache
from core.highlander_agent import HighlanderAgent
from core.observer import EssenceState
from core.verifier import parse_utc

TWINS = [
    "2026-12-16X12:00:00+00:00",           # arbitrary separator
    "2026-12-16T12:00:00.1234567+00:00",   # overprecise, truncated
    "2026-12-16T12:00:00+00:60",           # offset overflow carried
    "2026-12-16T12:00:00+00:00:99",        # offset seconds overflow
    "2026-W51T12:00:00+00:00",             # week without weekday
    "2026-12-16T12,5+00:00",               # fraction not on seconds
    "2026-12-16T12:00:00-00:00",           # unknown local offset
]


@pytest.mark.parametrize("value", TWINS)
def test_parse_utc_refuses_twins(value):
    assert parse_utc(value) is None


def test_parse_utc_honest_semantics_kept():
    assert parse_utc("2026-12-16T12:00:00+01:00") == datetime(
        2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert parse_utc("2026-12-16T12:00:00Z") == datetime(
        2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    assert parse_utc("2026-12-16T12:00:00-00:01") == datetime(
        2026, 12, 16, 12, 1, tzinfo=timezone.utc)
    # Still strict: naive and bare dates carry no zone to attest.
    assert parse_utc("2026-12-16T12:00:00") is None
    assert parse_utc("2026-12-16") is None


@pytest.mark.parametrize("value", TWINS)
def test_agent_parse_date_refuses_twins(value):
    assert HighlanderAgent._parse_date(value) is None


def test_agent_parse_date_no_str_forgery_and_honest_kept():
    class Evil:
        def __str__(self):
            return "2026-12-16T12:00:00+00:00"

    assert HighlanderAgent._parse_date(Evil()) is None
    assert HighlanderAgent._parse_date(0) is None
    assert HighlanderAgent._parse_date(None) is None
    # Honest spellings keep their old meaning (naive/date = UTC).
    assert HighlanderAgent._parse_date("2026-12-16T12:00:00+01:00") == \
        datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    assert HighlanderAgent._parse_date("2026-12-16") == \
        datetime(2026, 12, 16, tzinfo=timezone.utc)
    assert HighlanderAgent._parse_date("2026-12-16T12:00:00") == \
        datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", TWINS)
def test_observer_updated_at_refuses_twins(value):
    with pytest.raises(ValueError):
        EssenceState(owner="velan", scope="s", gist="g", goal="g",
                     updated_at=value)


@pytest.mark.parametrize("value", [
    "2026-12-16", "2026-12-16T12:00:00", "2026-12-16T12:00:00Z",
    "2026-12-16T12:00:00+01:00", "2026-W51-3T12:00:00+00:00",
])
def test_observer_updated_at_honest_kept(value):
    state = EssenceState(owner="velan", scope="s", gist="g", goal="g",
                         updated_at=value)
    assert state.updated_at == value


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.handler(query, kwargs)


class _Graphiti:
    def __init__(self, handler):
        self.driver = _Driver(handler)


@pytest.mark.parametrize("value", TWINS)
def test_last_erasure_at_refuses_twins(value):
    graphiti = _Graphiti(lambda q, kw: _Res([{"at": value}]))
    with pytest.raises(RuntimeError, match="invalid"):
        asyncio.run(eg.last_erasure_at(graphiti))


def test_last_erasure_at_canonical_utc():
    # Naive stored string: UTC, aware -- never read as local time by
    # a caller's .timestamp().
    graphiti = _Graphiti(lambda q, kw: _Res([{"at": "2026-12-16T12:00:00"}]))
    result = asyncio.run(eg.last_erasure_at(graphiti))
    assert result == datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    graphiti = _Graphiti(
        lambda q, kw: _Res([{"at": "2026-12-16T12:00:00+01:00"}]))
    result = asyncio.run(eg.last_erasure_at(graphiti))
    assert result == datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", TWINS)
def test_reference_time_refuses_twins_before_driver(value):
    graphiti = _Graphiti(lambda q, kw: _Res([{"n": 1}]))
    with pytest.raises(ValueError):
        asyncio.run(eg.live_previous_episode_uuids(graphiti, "grp", value))
    assert graphiti.driver.calls == []


def test_reference_time_honest_canonicalised_for_driver():
    calls = {"n": 0}

    def handler(query, kwargs):
        calls["n"] += 1
        return _Res([{"n": 1}]) if calls["n"] == 1 else _Res([])

    graphiti = _Graphiti(handler)
    assert asyncio.run(eg.live_previous_episode_uuids(
        graphiti, "grp", "2026-12-15T10:00:00+01:00")) == []
    ref = graphiti.driver.calls[1][1]["ref"]
    assert ref == datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)


def test_embedding_cache_twin_created_at_skipped(tmp_path):
    now = datetime.now(timezone.utc).isoformat()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({
        "honest|m": {"embedding": [1.0, 0.0], "created_at": now},
        "twin|m": {"embedding": [1.0, 0.0],
                   "created_at": "2026-12-16T12:00:00+00:60"},
        "unknown|m": {"embedding": [1.0, 0.0],
                      "created_at": "2026-12-16T12:00:00-00:00"},
    }), encoding="utf-8")
    cache = EmbeddingCache(max_size=10, cache_file=path)
    asyncio.run(cache._ensure_loaded())
    assert set(cache._cache) == {"honest|m"}
