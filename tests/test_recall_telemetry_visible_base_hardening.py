"""Recall telemetry: blank-glyph twin, phantom ids/stamps, fingerprint split.

Regression: U+1160 (Hangul filler, category Lo) was missing from the
blank set, so "user"+U+1160 minted a parallel telemetry partition;
punctuation-only ids ("...", "---", "___") attested phantom identity;
private-use/noncharacter/enclosing-mark/variation-selector glyphs
split one query into parallel fingerprints; punctuation-only stamps
and stamps with zero recalls attested self-contradicting provenance.
"""

import datetime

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
            return Result([{"recorded": len(kwargs["object_uuids"])}])
        if "recall_count" in query and self.records is not None:
            return Result(self.records)
        return Result()


class Graphiti:
    def __init__(self, records=None):
        self.driver = Driver(records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_id",
    ["user\u1160", "\u1160", "...", "---", "___", "***", "···", "a\u1160b"],
)
async def test_blank_twin_and_phantom_ids_refused(bad_id):
    graphiti = Graphiti()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id=bad_id, query="q", object_uuids=["a"]
        )
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id="u", query="q", object_uuids=[bad_id]
        )
    assert graphiti.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("good_id", ["Велан", "café", "user-1", "a.b", "☀", "😀", "123"])
async def test_visible_ids_still_record(good_id):
    result = await record_recall(
        Graphiti(), user_id=good_id, query="q", object_uuids=["obj-1"]
    )
    assert result["recorded"] == 1


@pytest.mark.parametrize(
    "glyph", ["\u1160", "\ufe0f", "\u20dd", "\ue000", "\u0378", "\U000e0100", "\u0488"]
)
def test_invisible_glyph_does_not_split_fingerprint(glyph):
    assert query_fingerprint("hello" + glyph + " world") == \
        query_fingerprint("hello world")


def test_fingerprint_punctuation_still_significant():
    assert query_fingerprint("hello!") != query_fingerprint("hello")
    assert len(query_fingerprint("привет мир")) == 64


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        {"recall_count": 3, "unique_queries": 1,
         "first_recalled_at": "...", "last_recalled_at": "---"},
        {"recall_count": 0, "unique_queries": 0,
         "first_recalled_at": "2026-12-15", "last_recalled_at": "2026-12-15"},
        {"recall_count": 3, "unique_queries": 1,
         "first_recalled_at": datetime.date(2030, 1, 1),
         "last_recalled_at": datetime.datetime(2020, 1, 1)},
        {"recall_count": 3, "unique_queries": 1,
         "first_recalled_at": datetime.datetime(2030, 1, 1),
         "last_recalled_at": datetime.date(2020, 1, 1)},
    ],
)
async def test_phantom_or_contradictory_stamps_attest_nothing(record):
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["first_recalled_at"] is None
    assert signals["last_recalled_at"] is None


@pytest.mark.asyncio
async def test_honest_stamps_still_pass():
    record = {"recall_count": 3, "unique_queries": 1,
              "first_recalled_at": "2026-12-01",
              "last_recalled_at": "2026-12-15"}
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a"
    )
    assert signals["first_recalled_at"] == "2026-12-01"
    assert signals["last_recalled_at"] == "2026-12-15"
    assert signals["recall_count"] == 3
