"""A completed DDL failure must not be served stale to the next caller.

Regression (2026-12-16 probe): caller A cancelled while constraint DDL
was in flight (shield kept it alive), the DDL then failed with nobody
waiting, and caller B received that stale failure instead of the retry
the module contract promises ("a failure is not cached"). force=True
racing an in-flight failing DDL likewise re-raised instead of
recreating.
"""

import asyncio

import pytest

from core.recall_telemetry import ensure_recall_constraints


class Driver:
    def __init__(self, fail_first=1):
        self.ddl = 0
        self.fail_first = fail_first
        self.gate = asyncio.Event()

    async def execute_query(self, query, **kwargs):
        if "CREATE CONSTRAINT" in query:
            self.ddl += 1
            await self.gate.wait()
            if self.fail_first:
                self.fail_first -= 1
                raise RuntimeError("ddl boom")

        class Result:
            records = []

        return Result()


class Graphiti:
    def __init__(self, fail_first=1):
        self.driver = Driver(fail_first)


@pytest.mark.asyncio
async def test_failure_completed_unwaited_retries_for_next_caller():
    graphiti = Graphiti()
    first = asyncio.ensure_future(ensure_recall_constraints(graphiti))
    await asyncio.sleep(0.05)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    graphiti.driver.gate.set()  # DDL now fails with nobody waiting
    await asyncio.sleep(0.05)
    await ensure_recall_constraints(graphiti)  # transparent retry
    assert graphiti.driver.ddl == 3  # 1 failed + 2 recreated


@pytest.mark.asyncio
async def test_force_racing_inflight_failure_still_recreates():
    graphiti = Graphiti()
    first = asyncio.ensure_future(ensure_recall_constraints(graphiti))
    await asyncio.sleep(0.05)
    forced = asyncio.ensure_future(
        ensure_recall_constraints(graphiti, force=True))
    await asyncio.sleep(0.05)
    graphiti.driver.gate.set()
    with pytest.raises(RuntimeError):
        await first  # the original attempt honestly failed
    await forced  # force waited it out, then recreated
    assert graphiti.driver.ddl == 3


@pytest.mark.asyncio
async def test_shared_inflight_failure_still_reported_to_waiters():
    graphiti = Graphiti()
    graphiti.driver.gate.set()
    results = await asyncio.gather(
        ensure_recall_constraints(graphiti),
        ensure_recall_constraints(graphiti),
        return_exceptions=True,
    )
    assert all(isinstance(r, RuntimeError) for r in results)
    await ensure_recall_constraints(graphiti)  # next call retries
    assert graphiti.driver.ddl == 3


@pytest.mark.asyncio
async def test_success_stays_cached_once():
    graphiti = Graphiti(fail_first=0)
    graphiti.driver.gate.set()
    await ensure_recall_constraints(graphiti)
    await ensure_recall_constraints(graphiti)
    assert graphiti.driver.ddl == 2
