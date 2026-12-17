"""Memory doctor probes must actually be time-bounded (2026-12-16).

Probed defects: ``asyncio.wait_for`` let a cancellation-swallowing
driver hang ``collect_memory_status`` forever despite
``timeout_seconds=0.2``, and a driver that swallowed the timeout
cancellation and returned ``{"ok": 1}`` was attested neo4j "ok".
Both probe sites now use ``core.driver_bounds.bounded_await``; the
abandoned probe is read-only and its late result is never attested.
"""
import asyncio
import time

from core import memory_doctor


class _Res:
    def __init__(self, records):
        self.records = records


class _Graphiti:
    def __init__(self, driver):
        self.driver = driver


def _by_name(status):
    return {c["name"]: c for c in status["checks"]}


def test_swallowing_driver_cannot_forge_ok_after_budget():
    class _Forge:
        async def execute_query(self, cypher, **params):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return _Res([{"ok": 1}])

    start = time.monotonic()
    status = asyncio.run(memory_doctor.collect_memory_status(
        _Graphiti(_Forge()), timeout_seconds=0.2))
    assert time.monotonic() - start < 2
    check = _by_name(status)["neo4j"]
    assert check["status"] == "error"
    assert "TimeoutError" in check["details"][0]


def test_swallowing_driver_cannot_hang_doctor():
    class _Hang:
        # Swallows cancellation a bounded number of times so the
        # abandoned task still ends and loop shutdown is not delayed.
        async def execute_query(self, cypher, **params):
            for _ in range(20):
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    continue
            return _Res([{"ok": 1}])

    start = time.monotonic()
    status = asyncio.run(memory_doctor.collect_memory_status(
        _Graphiti(_Hang()), timeout_seconds=0.2))
    assert time.monotonic() - start < 2
    assert _by_name(status)["neo4j"]["status"] == "error"


def test_swallowing_deep_search_cannot_forge_retrieval_ok(monkeypatch):
    class _Honest:
        async def execute_query(self, cypher, **params):
            return _Res([{"ok": 1}])

    class _Memory:
        def __init__(self, *args):
            pass

        async def search_memory(self, *args, **kwargs):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                class _Result:
                    total_episodes = total_entities = 0
                    total_edges = total_communities = 0

                return _Result()

    monkeypatch.setattr(memory_doctor, "MemoryOps", _Memory)
    start = time.monotonic()
    status = asyncio.run(memory_doctor.collect_memory_status(
        _Graphiti(_Honest()), deep=True, deep_timeout_seconds=0.2))
    # Outer budget is deep+1s; forged return must not attest "ok".
    assert time.monotonic() - start < 3
    check = _by_name(status)["semantic_retrieval"]
    assert check["status"] == "error"
    assert "TimeoutError" in check["details"][0]


def test_honest_driver_still_ok_and_outer_cancel_propagates():
    class _Honest:
        async def execute_query(self, cypher, **params):
            return _Res([{"ok": 1}])

    status = asyncio.run(memory_doctor.collect_memory_status(
        _Graphiti(_Honest()), timeout_seconds=0.5))
    assert _by_name(status)["neo4j"]["status"] == "ok"

    class _Slow:
        async def execute_query(self, cypher, **params):
            await asyncio.sleep(10)
            return _Res([{"ok": 1}])

    async def _cancelled():
        task = asyncio.ensure_future(memory_doctor.collect_memory_status(
            _Graphiti(_Slow()), timeout_seconds=5))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    assert asyncio.run(_cancelled()) is True
