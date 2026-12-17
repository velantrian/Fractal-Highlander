"""Recall telemetry Mc-virama / currency-phantom hardening.

The 9 Mc viramas / musical stems render as nothing but were absent
from this module's invisible set: ids were refused only via
text_utils' mixed-script gate, and "hello"+virama split one query
into a parallel fingerprint (also splitting a negating word).
A bare currency sign ("$"/"€"/"£", category Sc) attested a phantom
user/object id and stamp because the visible base was LNS.
"""
import pytest

from core.recall_telemetry import (
    query_fingerprint,
    read_recall_signals,
    record_recall,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
CURRENCY = ["$", "€", "£"]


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
@pytest.mark.parametrize("virama", VIRAMAS)
async def test_virama_twin_ids_refused(virama):
    for bad_id in ("123" + virama, "Велан" + virama, "☀" + virama,
                   "e1-2" + virama, virama):
        graphiti = Graphiti()
        with pytest.raises(ValueError):
            await record_recall(
                graphiti, user_id=bad_id, query="q", object_uuids=["a"])
        with pytest.raises(ValueError):
            await record_recall(
                graphiti, user_id="u", query="q", object_uuids=[bad_id])
        with pytest.raises(ValueError):
            await read_recall_signals(
                graphiti, user_id=bad_id, object_uuid="a")
        assert graphiti.driver.calls == []


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_does_not_split_fingerprint(virama):
    assert query_fingerprint("hello" + virama) == \
        query_fingerprint("hello")
    assert query_fingerprint("hel" + virama + "lo world") == \
        query_fingerprint("hello world")
    with pytest.raises(ValueError):
        query_fingerprint(virama)


@pytest.mark.asyncio
@pytest.mark.parametrize("phantom", CURRENCY)
async def test_currency_phantom_id_and_stamp_refused(phantom):
    graphiti = Graphiti()
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id=phantom, query="q", object_uuids=["a"])
    with pytest.raises(ValueError):
        await record_recall(
            graphiti, user_id="u", query="q", object_uuids=[phantom])
    assert graphiti.driver.calls == []
    record = {"recall_count": 3, "unique_queries": 1,
              "first_recalled_at": phantom,
              "last_recalled_at": phantom}
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a")
    assert signals["first_recalled_at"] is None
    assert signals["last_recalled_at"] is None


@pytest.mark.asyncio
async def test_legit_visible_ids_and_queries_kept():
    for good_id in ("$100", "☀", "का", "Велан", "café", "123"):
        result = await record_recall(
            Graphiti(), user_id=good_id, query="q",
            object_uuids=["obj-1"])
        assert result["recorded"] == 1
    # Visible Mc (U+093E) is real text, not an invisible virama.
    assert query_fingerprint("का hello") != query_fingerprint("hello")
    assert query_fingerprint("$100 budget") != \
        query_fingerprint("100 budget")
    record = {"recall_count": 3, "unique_queries": 1,
              "first_recalled_at": "2026-12-01",
              "last_recalled_at": "2026-12-15"}
    signals = await read_recall_signals(
        Graphiti([record]), user_id="u", object_uuid="a")
    assert signals["first_recalled_at"] == "2026-12-01"
