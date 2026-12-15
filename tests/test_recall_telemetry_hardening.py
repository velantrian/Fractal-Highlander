"""Recall telemetry boundary: identity keys, bounded ids, honest counts.

Regression: object_uuids="abc" recorded one row per character, a dict
recorded its keys, 123/None/True coerced to id strings, bidi/whitespace
user ids minted parallel telemetry partitions, 100k uuids went to the
graph unbounded, a lone surrogate crashed query_fingerprint, and garbage
DB counts (True/-5/NaN/10**30/missing keys) were attested or crashed.
"""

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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_uuids",
    ["abc", b"abc", {"a": 1}, None, [123], [None], [True], ["a\u202eb"], ["x\ny"], ["a b"]],
)
async def test_record_recall_rejects_non_id_uuids(bad_uuids):
    graphiti = Graphiti()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id="u", query="q", object_uuids=bad_uuids
        )
    assert graphiti.driver.calls == []  # nothing reached the graph


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_user", ["", "  ", "u\u202eadmin", "u\u200bser", 123, None, "u" * 201]
)
async def test_record_recall_rejects_lookalike_user(bad_user):
    graphiti = Graphiti()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id=bad_user, query="q", object_uuids=["a"]
        )
    assert graphiti.driver.calls == []


@pytest.mark.asyncio
async def test_record_recall_bounds_and_dedupes_uuids():
    graphiti = Graphiti()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti,
            user_id="u",
            query="q",
            object_uuids=[f"u{i}" for i in range(1001)],
        )
    result = await record_recall(
        graphiti, user_id=" u ", query="q", object_uuids=["b", "a", "b", " "]
    )
    assert result["recorded"] == 2
    write = graphiti.driver.calls[-1][1]
    assert write["user_id"] == "u"
    assert write["object_uuids"] == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records",
    [[{"recorded": True}], [{"recorded": -1}], [{"recorded": 99}], [{}], ["junk"]],
)
async def test_record_recall_garbage_recorded_attests_zero(records):
    result = await record_recall(
        Graphiti(records), user_id="u", query="q", object_uuids=["a"]
    )
    assert result["recorded"] == 0
    assert result["authoritative"] is False


def test_query_fingerprint_typed_bounded_surrogate_safe():
    with pytest.raises(ValueError):
        query_fingerprint(None)
    with pytest.raises(ValueError):
        query_fingerprint("x" * 200_001)
    assert len(query_fingerprint("\ud800hello")) == 64
    assert query_fingerprint(" Hello  World ") == query_fingerprint("hello world")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        {"recall_count": True, "unique_queries": "7"},
        {"recall_count": -5, "unique_queries": 10**30},
        {"recall_count": float("nan"), "unique_queries": 2.9},
        {},
        "junk",
    ],
)
async def test_read_signals_garbage_counts_attest_zero(record):
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 0
    assert signals["unique_queries"] == 0
    assert signals["authoritative"] is False


@pytest.mark.asyncio
async def test_read_signals_valid_and_id_validation():
    record = {
        "recall_count": 7,
        "unique_queries": 2,
        "first_recalled_at": "2026-12-15",
        "last_recalled_at": "x" * 100,
    }
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["recall_count"] == 7
    assert signals["unique_queries"] == 2
    assert signals["last_recalled_at"] is None  # unbounded stamp dropped
    with pytest.raises(ValueError):
        await read_recall_signals(Graphiti(), user_id="", object_uuid="a")
    with pytest.raises(ValueError):
        await read_recall_signals(
            Graphiti(), user_id="u", object_uuid="a\u202eb"
        )
