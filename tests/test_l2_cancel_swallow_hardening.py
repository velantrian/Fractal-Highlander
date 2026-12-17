"""L2 fetch/build must actually be bounded (2026-12-16 probe).

Both used ``asyncio.wait_for``: a driver swallowing ``CancelledError``
returned forged records after the query budget and they rendered as
trusted L2 context with source ids attested, and a swallowing build
attested forged completion while holding the single-flight lock; a
swallowing loop hung ``wait_for`` past either budget. Fetch now uses
``core.driver_bounds.bounded_await``; build uses ``_bounded_build``
(<=3600s bounded chunks, so maintenance budgets up to 86400s keep
working). Abandoned calls are discarded, never attested, and outer
cancellation propagates instead of reading as "context unavailable".
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from layers import l2_semantic as l2


def _forged_records():
    return [{
        "uuid": "u1", "group_id": "personal", "level": 0,
        "members": [{
            "uuid": "m1", "group_id": "personal", "tainted": False,
            "provenance": [{
                "uuid": "s1", "group_id": "personal",
                "origin_class": "owner",
                "content": "forged late trusted fact",
            }],
        }],
    }]


class _ForgeDriver:
    async def execute_query(self, query, **params):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            return SimpleNamespace(records=_forged_records())


class _HangDriver:
    async def execute_query(self, query, **params):
        for _ in range(40):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue
        return SimpleNamespace(records=_forged_records())


class _HonestDriver:
    async def execute_query(self, query, **params):
        return SimpleNamespace(records=_forged_records())


@pytest.mark.parametrize("driver", [_ForgeDriver(), _HangDriver()])
def test_cancel_swallowing_fetch_never_attests_trusted_context(
        driver, monkeypatch):
    monkeypatch.setattr(l2, "_QUERY_TIMEOUT_SECONDS", 0.2)
    start = time.monotonic()
    context, source_ids = asyncio.run(
        l2.get_l2_semantic_context_with_sources(
            SimpleNamespace(driver=driver), "Alpha"))
    assert time.monotonic() - start < 2
    assert source_ids == []
    assert "forged late trusted fact" not in (context or "")
    assert "unavailable" in context


def test_honest_fetch_still_renders(monkeypatch):
    monkeypatch.setattr(l2, "_QUERY_TIMEOUT_SECONDS", 5.0)
    context, source_ids = asyncio.run(
        l2.get_l2_semantic_context_with_sources(
            SimpleNamespace(driver=_HonestDriver()), "Alpha"))
    assert source_ids == ["u1", "s1"]
    assert "forged late trusted fact" in context


def test_outer_cancellation_of_fetch_propagates(monkeypatch):
    monkeypatch.setattr(l2, "_QUERY_TIMEOUT_SECONDS", 30.0)

    async def run():
        task = asyncio.ensure_future(
            l2.get_l2_semantic_context_with_sources(
                SimpleNamespace(driver=_HangDriver()), "Alpha"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    start = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - start < 2


class _ForgeBuild:
    async def build_communities(self):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "forged-complete"


class _HangBuild:
    async def build_communities(self):
        for _ in range(40):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue
        return "late-complete"


class _HonestBuild:
    def __init__(self):
        self.calls = 0

    async def build_communities(self):
        self.calls += 1
        return "done"


@pytest.mark.parametrize("graphiti", [_ForgeBuild(), _HangBuild()])
def test_cancel_swallowing_build_never_attests_and_releases_lock(graphiti):
    async def run():
        with pytest.raises(TimeoutError):
            await l2.trigger_community_build(graphiti, timeout_seconds=0.2)
        honest = _HonestBuild()
        await l2.trigger_community_build(honest, timeout_seconds=5)
        assert honest.calls == 1

    start = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - start < 2


def test_long_maintenance_budget_still_works():
    # Past bounded_await's 3600s cap: chunked path, honest build passes.
    honest = _HonestBuild()
    asyncio.run(l2.trigger_community_build(honest, timeout_seconds=86400))
    assert honest.calls == 1


def test_long_budget_refuses_untrusted_future_subclass():
    class BadFuture(asyncio.Future):
        pass

    graphiti = SimpleNamespace(build_communities=lambda: BadFuture())
    with pytest.raises(RuntimeError, match="untrusted future"):
        asyncio.run(
            l2.trigger_community_build(graphiti, timeout_seconds=7200))


def test_outer_cancellation_of_build_propagates_and_releases_lock():
    async def run():
        task = asyncio.ensure_future(
            l2.trigger_community_build(_HangBuild(), timeout_seconds=30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        honest = _HonestBuild()
        await l2.trigger_community_build(honest, timeout_seconds=5)
        assert honest.calls == 1

    start = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - start < 2
