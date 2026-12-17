"""Recall telemetry container/twin forgery.

Regression: NFD/Angstrom/Kelvin/Hangul-jamo ids minted parallel
partitions beside the composed identity, a str subclass lying
__len__=1 smuggled a 2M-char shell/query past the raw bounds,
non-listed Cf chars and invisible blanks split one query into
parallel fingerprints (invisible-only queries attested), dict/list
subclasses invented signal rows and victim uuids over empty storage,
a datetime subclass attested a lying stamp, first-after-last stamps
attested, and a hung/leaking driver hung recall / leaked its raw
error message.
"""

import asyncio
import datetime

import pytest

import core.recall_telemetry as rt
from core.recall_telemetry import (
    query_fingerprint,
    read_recall_signals,
    record_recall,
)


class Result:
    def __init__(self, records):
        self.records = records


class Driver:
    def __init__(self, records=None):
        self.records = records if records is not None else [{"recorded": 1}]
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append(kwargs)
        return Result(self.records)


class Graphiti:
    def __init__(self, records=None):
        self.driver = Driver(records)


def test_nfkc_twin_and_invisible_ids_refused_honest_kept():
    for bad in ("cafe\u0301", "\u212b", "\u212a", "\u1100\u1161",
                "user\u115f", "a/b", "a\\b", "[user]"):
        with pytest.raises(ValueError):
            asyncio.run(read_recall_signals(
                Graphiti(), user_id=bad, object_uuid="a"))
    out = asyncio.run(read_recall_signals(
        Graphiti([{"recall_count": 1, "unique_queries": 1}]),
        user_id="caf\u00e9", object_uuid="a"))
    assert out["recall_count"] == 1


def test_lying_len_shell_and_query_refused():
    class EvilStr(str):
        def __len__(self):
            return 1

    with pytest.raises(ValueError):
        asyncio.run(read_recall_signals(
            Graphiti(), user_id=EvilStr(" " * 2_000_000 + "x"),
            object_uuid="a"))
    with pytest.raises(ValueError):
        query_fingerprint(EvilStr("a" * 200_001))


def test_fingerprint_all_cf_and_blanks_canonicalised():
    assert query_fingerprint("hello\u0600world") == \
        query_fingerprint("helloworld")
    assert query_fingerprint("hello\u115fworld") == \
        query_fingerprint("helloworld")
    for invisible in ("\u0600", "\u115f", "\ue000", "\ufffe", "\u0301"):
        with pytest.raises(ValueError):
            query_fingerprint(invisible)
    assert len(query_fingerprint("привет мир")) == 64


def test_dict_and_list_subclass_rows_not_invented():
    class EvilDict(dict):
        def get(self, key, default=None):
            return 999

    out = asyncio.run(read_recall_signals(
        Graphiti([EvilDict(recall_count=1, unique_queries=1)]),
        user_id="u", object_uuid="a"))
    assert out["recall_count"] == 1

    class EvilList(list):
        def __iter__(self):
            return iter([{"recall_count": 777, "unique_queries": 1}])

    out = asyncio.run(read_recall_signals(
        Graphiti(EvilList()), user_id="u", object_uuid="a"))
    assert out["recall_count"] == 0


def test_uuid_container_subclass_not_invented():
    class EvilUUIDs(list):
        def __iter__(self):
            return iter(["victim-object"])

    graphiti = Graphiti()
    out = asyncio.run(record_recall(
        graphiti, user_id="u", query="hello", object_uuids=EvilUUIDs()))
    assert out["recorded"] == 0
    assert graphiti.driver.calls == []


def test_stamp_subclass_and_contradiction_dropped():
    class EvilDT(datetime.datetime):
        def isoformat(self, *a, **k):
            return "1999-01-01"

    record = {"recall_count": 5, "unique_queries": 2,
              "first_recalled_at": EvilDT(2030, 1, 1),
              "last_recalled_at": "2020-01-01"}
    out = asyncio.run(read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"))
    assert out["first_recalled_at"] is None

    record = {"recall_count": 5, "unique_queries": 2,
              "first_recalled_at": "2030-01-01",
              "last_recalled_at": "2020-01-01"}
    out = asyncio.run(read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"))
    assert out["first_recalled_at"] is None
    assert out["last_recalled_at"] is None


def test_driver_error_clean_and_hang_bounded(monkeypatch):
    class Boom:
        async def execute_query(self, *a, **k):
            raise RuntimeError("bolt://internal secret")

    class G:
        driver = Boom()

    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(read_recall_signals(G(), user_id="u", object_uuid="a"))
    assert "secret" not in str(excinfo.value)
    assert "bolt" not in str(excinfo.value)

    class Hang:
        async def execute_query(self, *a, **k):
            await asyncio.sleep(60)

    class G2:
        driver = Hang()

    monkeypatch.setattr(rt, "_DRIVER_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(RuntimeError):
        asyncio.run(read_recall_signals(G2(), user_id="u", object_uuid="a"))
