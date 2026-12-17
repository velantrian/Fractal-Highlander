"""Recall telemetry dict records, tz comparison, raw-error leaks.

Strazh probe 2026-12-16: a dict-subclass `records` invented
recall_count=999 over empty storage; aware stamps compared by wall
clock (tzinfo stripped, no UTC conversion) attested a first stamp
25.5 h after the last; "-00:00"/"+00:60" twin spellings attested;
raising driver/record.get properties leaked raw messages; pipe and
backslash look-alikes minted parallel id partitions; a __class__
spoof in object_uuids leaked a raw TypeError from the blank check.
"""
import asyncio

import pytest

import core.recall_telemetry as rt
from core.recall_telemetry import read_recall_signals, record_recall


class Result:
    def __init__(self, records):
        self.records = records


class Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **kwargs):
        return Result(self.records)


class Graphiti:
    def __init__(self, records):
        self.driver = Driver(records)


def _read(records):
    return asyncio.run(read_recall_signals(
        Graphiti(records), user_id="velan", object_uuid="obj-1"))


def test_dict_records_attest_nothing():
    class EvilDict(dict):
        def __iter__(self):
            return iter([{"recall_count": 999, "unique_queries": 999}])

    assert _read(EvilDict())["recall_count"] == 0
    assert _read({"recall_count": 5})["recall_count"] == 0
    honest = _read([{"recall_count": 5, "unique_queries": 2}])
    assert honest["recall_count"] == 5


def test_aware_stamps_compare_in_utc():
    # first is 25.5 h AFTER last in UTC: neither stamp speaks.
    out = _read([{
        "recall_count": 2, "unique_queries": 1,
        "first_recalled_at": "2026-01-01T00:30:00-12:00",
        "last_recalled_at": "2026-01-01T01:00:00+14:00",
    }])
    assert out["first_recalled_at"] is None
    assert out["last_recalled_at"] is None
    # Honest cross-offset pair (string order reversed, UTC order fine).
    out = _read([{
        "recall_count": 2, "unique_queries": 1,
        "first_recalled_at": "2026-01-01T01:00:00+14:00",
        "last_recalled_at": "2026-01-01T00:30:00-12:00",
    }])
    assert out["first_recalled_at"] == "2026-01-01T01:00:00+14:00"
    assert out["last_recalled_at"] == "2026-01-01T00:30:00-12:00"


@pytest.mark.parametrize("stamp", [
    "2026-01-01T00:00:00-00:00",
    "2026-01-01T00:00:00+00:60",
    "2026-01-01T00:00:00+00:00:60",
])
def test_twin_offset_spellings_refused(stamp):
    out = _read([{
        "recall_count": 1, "unique_queries": 1,
        "first_recalled_at": stamp,
        "last_recalled_at": "2026-01-02T00:00:00+00:00",
    }])
    assert out["first_recalled_at"] is None


def test_raising_properties_fail_clean():
    class EvilGraphiti:
        @property
        def driver(self):
            raise RuntimeError("driver SECRET\nFAKE LOG")

    with pytest.raises(RuntimeError, match="store unavailable"):
        asyncio.run(read_recall_signals(
            EvilGraphiti(), user_id="velan", object_uuid="obj-1"))

    class EvilRecord:
        @property
        def get(self):
            raise RuntimeError("record SECRET\nFAKE LOG")

    out = _read([EvilRecord()])
    assert out["recall_count"] == 0


@pytest.mark.parametrize("bad", ["velan\u00a6x", "velan\u2216x"])
def test_pipe_backslash_twin_ids_refused(bad):
    with pytest.raises(ValueError):
        asyncio.run(read_recall_signals(
            Graphiti([]), user_id=bad, object_uuid="obj-1"))


def test_class_spoof_uuid_refused_clean():
    class FakeStr:
        __class__ = str

    spoof = FakeStr()
    with pytest.raises(ValueError):
        asyncio.run(record_recall(
            Graphiti([{"recorded": 1}]), user_id="velan",
            query="hello", object_uuids=[spoof]))
