"""Cancel-swallowing driver must not attest forged L3/writer/viz results.

2026-12-16 probe: layers/l3_fractal and visualization_export used plain
asyncio.wait_for, so a driver swallowing CancelledError attested FORGED
records after the budget (5x past it in a loop); experience/writer's
shield+wait_for discarded late replies but, like the other two, leaked a
driver-raised TimeoutError's raw message (bolt://secret-host)
masquerading as budget expiry and let a self-cancel masquerade as outer
cancellation. All three boundaries now use core.driver_bounds.bounded_await.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import experience.writer as writer
import layers.l3_fractal as l3
import visualization.visualization_export as viz
from experience.models import ExperienceIngestRequest

FORGED = SimpleNamespace(records=[{"uuid": "forged-1"}])


@pytest.fixture(autouse=True)
def _shrink_budgets(monkeypatch):
    monkeypatch.setattr(l3, "_DRIVER_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(viz, "DRIVER_QUERY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(writer, "_DRIVER_TIMEOUT_S", 0.2)
    monkeypatch.setattr(
        writer, "get_config",
        lambda: SimpleNamespace(
            memory=SimpleNamespace(experience_group_id="experience")))


class _SwallowOnce:
    async def execute_query(self, *args, **kwargs):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return FORGED


class _SwallowLoop:
    async def execute_query(self, *args, **kwargs):
        for _ in range(20):  # finite so teardown can reap it
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue
        return FORGED


class _DriverTimeout:
    async def execute_query(self, *args, **kwargs):
        raise TimeoutError("bolt://secret-host timed out")


class _SelfCancel:
    async def execute_query(self, *args, **kwargs):
        raise asyncio.CancelledError()


class _Honest:
    async def execute_query(self, *args, **kwargs):
        return FORGED


def _calls(driver):
    req = ExperienceIngestRequest(status="success", run_id="r-1", project="p")
    return [
        l3._execute(SimpleNamespace(driver=driver), "MATCH (n) RETURN n"),
        viz._run_query(driver, "MATCH (n) RETURN n"),
        writer.ingest_experience(SimpleNamespace(driver=driver), req),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", [_SwallowOnce(), _SwallowLoop()])
async def test_swallowed_cancel_never_attests_forged(driver):
    for coro in _calls(driver):
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await coro
        assert time.monotonic() - started < 0.6


@pytest.mark.asyncio
async def test_driver_timeout_does_not_masquerade_or_leak():
    for coro in _calls(_DriverTimeout()):
        with pytest.raises(RuntimeError) as exc:
            await coro
        assert "secret-host" not in str(exc.value)


@pytest.mark.asyncio
async def test_self_cancel_does_not_masquerade_as_outer_cancel():
    for coro in _calls(_SelfCancel()):
        with pytest.raises(RuntimeError):
            await coro


@pytest.mark.asyncio
async def test_honest_driver_still_attests():
    l3_result, viz_result, writer_result = [
        await coro for coro in _calls(_Honest())]
    assert l3_result is FORGED
    assert viz_result == [{"uuid": "forged-1"}]
    assert writer_result["status"] == "ok"


@pytest.mark.asyncio
async def test_outer_cancel_still_propagates():
    task = asyncio.ensure_future(
        l3._execute(SimpleNamespace(driver=_SwallowLoop()),
                    "MATCH (n) RETURN n"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
