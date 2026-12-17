"""Recall telemetry skeleton twins: one object, one signal.

Probed 2026-12-16: twin object_uuids in one recall ("l1"+"I1",
"O0"+"00", Latin "ace"+Cyrillic "асе") recorded two telemetry
rows rendering as one object. First spelling wins verbatim;
S/5, Z/2 stay distinct; singleton twin-shaped id stays valid.
"""

import pytest

from core.recall_telemetry import record_recall


class Result:
    def __init__(self, records=None):
        self.records = records or []


class Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if "RETURN count(r) AS recorded" in query:
            return Result([{"recorded": len(kwargs["object_uuids"])}])
        return Result()


class Graphiti:
    def __init__(self):
        self.driver = Driver()


def sent_uuids(graphiti):
    for _query, kwargs in graphiti.driver.calls:
        if "object_uuids" in kwargs:
            return kwargs["object_uuids"]
    raise AssertionError("no write reached the driver")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pair",
    [
        ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
        ("Ox", "Ох"), ("log1", "logl"), ("data_o", "data_0"),
        ("B1", "В1"), ("H1", "Η1"), ("U1", "u1"),
    ],
)
async def test_twin_uuids_record_one_object(pair):
    graphiti = Graphiti()
    result = await record_recall(
        graphiti, user_id="u", query="q", object_uuids=list(pair)
    )
    assert sent_uuids(graphiti) == [pair[0]]
    assert result["recorded"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("pair", [("s5", "55"), ("z2", "22"), ("abc", "abd")])
async def test_distinct_uuids_stay_two(pair):
    graphiti = Graphiti()
    result = await record_recall(
        graphiti, user_id="u", query="q", object_uuids=list(pair)
    )
    assert sorted(sent_uuids(graphiti)) == sorted(pair)
    assert result["recorded"] == 2


@pytest.mark.asyncio
async def test_singleton_twin_shaped_and_exact_dup():
    graphiti = Graphiti()
    result = await record_recall(
        graphiti, user_id="u", query="q", object_uuids=["асе", "асе"]
    )
    assert sent_uuids(graphiti) == ["асе"]
    assert result["recorded"] == 1
