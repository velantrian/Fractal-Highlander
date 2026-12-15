"""Recall-telemetry constraints are schema: ensure once per driver.

Regression: record_recall re-ran both CREATE CONSTRAINT statements on
every call (2 of its 3 graph round trips), and concurrent first recalls
raced duplicate DDL against the same database.
"""

import asyncio

import pytest

from core.recall_telemetry import ensure_recall_constraints, record_recall


class Result:
    def __init__(self, records=None):
        self.records = records or []


class Driver:
    def __init__(self, fail_ddl=0):
        self.queries = []
        self.fail_ddl = fail_ddl

    async def execute_query(self, query, **kwargs):
        self.queries.append(query)
        await asyncio.sleep(0)
        if self.fail_ddl and "CREATE CONSTRAINT" in query:
            self.fail_ddl -= 1
            raise RuntimeError("ddl boom")
        if "RETURN count(r) AS recorded" in query:
            return Result([{"recorded": len(kwargs["object_uuids"])}])
        return Result()

    @property
    def ddl_count(self):
        return sum("CREATE CONSTRAINT" in q for q in self.queries)


class Graphiti:
    def __init__(self, fail_ddl=0):
        self.driver = Driver(fail_ddl)


@pytest.mark.asyncio
async def test_constraints_created_once_across_recalls():
    graphiti = Graphiti()
    for i in range(5):
        await record_recall(
            graphiti, user_id="u", query=f"q{i}", object_uuids=["a"]
        )
    assert graphiti.driver.ddl_count == 2
    assert len(graphiti.driver.queries) == 5 + 2  # one write per recall


@pytest.mark.asyncio
async def test_concurrent_first_recalls_share_one_ddl():
    graphiti = Graphiti()
    await asyncio.gather(*[
        record_recall(graphiti, user_id="u", query=f"q{i}", object_uuids=["a"])
        for i in range(10)
    ])
    assert graphiti.driver.ddl_count == 2


@pytest.mark.asyncio
async def test_failed_ddl_is_not_cached_and_retries():
    graphiti = Graphiti(fail_ddl=1)
    with pytest.raises(RuntimeError):
        await record_recall(graphiti, user_id="u", query="q", object_uuids=["a"])
    result = await record_recall(
        graphiti, user_id="u", query="q", object_uuids=["a"]
    )
    assert result["recorded"] == 1


@pytest.mark.asyncio
async def test_new_driver_ensures_again_and_force_recreates():
    first, second = Graphiti(), Graphiti()
    await record_recall(first, user_id="u", query="q", object_uuids=["a"])
    await record_recall(second, user_id="u", query="q", object_uuids=["a"])
    assert first.driver.ddl_count == 2
    assert second.driver.ddl_count == 2  # different database, own schema

    await ensure_recall_constraints(first, force=True)
    assert first.driver.ddl_count == 4  # external schema reset escape hatch
