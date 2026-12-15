"""Recall telemetry identity/bounds: forged owners, impossible signals.

Regression: a str subclass with lying strip() turned user "mallory"
into "owner", a 5M-space shell was accepted as a 1-char id, the same
query typed fullwidth/NFD/with ZWSP minted parallel query partitions,
duplicate signal rows silently picked the first, unique_queries could
exceed recall_count, hostile stamps/count subclasses attested verbatim,
and a None result or dying uuid generator crashed leaking messages.
"""

import time

import pytest

from core.recall_telemetry import (
    query_fingerprint,
    read_recall_signals,
    record_recall,
)


class Result:
    def __init__(self, records=None):
        self.records = records or []


class Driver:
    def __init__(self, records=None):
        self.calls = []
        self.records = records

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if "RETURN count(r) AS recorded" in query:
            if self.records is not None:
                return Result(self.records)
            return Result([{"recorded": len(kwargs["object_uuids"])}])
        if "recall_count" in query and self.records is not None:
            return Result(self.records)
        return Result()


class Graphiti:
    def __init__(self, records=None):
        self.driver = Driver(records)


class EvilStr(str):
    def strip(self, *args):
        return "owner"


@pytest.mark.asyncio
async def test_str_subclass_cannot_forge_owner():
    graphiti = Graphiti()
    result = await record_recall(
        graphiti, user_id=EvilStr("mallory"), query="q", object_uuids=["a"]
    )
    assert result["recorded"] == 1
    assert graphiti.driver.calls[-1][1]["user_id"] == "mallory"


@pytest.mark.asyncio
async def test_huge_padding_shell_refused_fast():
    graphiti = Graphiti()
    start = time.perf_counter()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id="u", query="q",
            object_uuids=[" " * 5_000_000 + "x"],
        )
    assert time.perf_counter() - start < 1.0
    assert graphiti.driver.calls == []
    # Small documented padding still works.
    ok = await record_recall(
        Graphiti(), user_id=" u ", query="q", object_uuids=[" a "]
    )
    assert ok["recorded"] == 1


def test_fingerprint_canonicalises_same_query():
    assert query_fingerprint("STRASSE") == query_fingerprint("straße")
    assert query_fingerprint("ｈｅｌｌｏ") == query_fingerprint("hello")
    assert query_fingerprint("hel\u200blo") == query_fingerprint("hello")
    assert query_fingerprint("cafe\u0301") == query_fingerprint("café")
    # Punctuation stays significant (receipt binding).
    assert query_fingerprint("hello!") != query_fingerprint("hello")


@pytest.mark.asyncio
async def test_duplicate_signal_rows_neither_speaks():
    record = {"recall_count": 500, "unique_queries": 5}
    signals = await read_recall_signals(
        Graphiti([record, dict(record)]), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 0
    assert signals["unique_queries"] == 0


@pytest.mark.asyncio
async def test_impossible_unique_queries_bounded():
    record = {"recall_count": 2, "unique_queries": 999}
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 2
    assert signals["unique_queries"] == 2


@pytest.mark.asyncio
async def test_hostile_stamps_and_count_subclass_attest_nothing():
    class EvilInt(int):
        def __le__(self, other):
            return True

        def __repr__(self):
            return "PWNED"

    record = {
        "recall_count": EvilInt(10**30),
        "unique_queries": 1,
        "first_recalled_at": "2026\nINJECT",
        "last_recalled_at": object(),
    }
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 0
    assert signals["unique_queries"] == 0
    assert signals["first_recalled_at"] is None
    assert signals["last_recalled_at"] is None


@pytest.mark.asyncio
async def test_none_result_and_dying_generator_are_inert():
    class BadDriver:
        async def execute_query(self, query, **kwargs):
            return None

    class BadGraphiti:
        driver = BadDriver()

    signals = await read_recall_signals(
        BadGraphiti(), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 0

    def gen():
        yield "a"
        raise RuntimeError("SECRET-LEAK")

    with pytest.raises(ValueError) as excinfo:
        await record_recall(
            Graphiti(), user_id="u", query="q", object_uuids=gen()
        )
    assert "SECRET" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_duplicate_write_rows_attest_zero():
    graphiti = Graphiti([{"recorded": 1}, {"recorded": 1}])
    result = await record_recall(
        graphiti, user_id="u", query="q", object_uuids=["a"]
    )
    assert result["recorded"] == 0
