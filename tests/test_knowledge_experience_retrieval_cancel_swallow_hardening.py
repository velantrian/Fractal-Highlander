"""Cancel-swallowing driver must not attest forged retrieval rows.

2026-12-16 probe: knowledge/retrieval and experience/retrieval used
asyncio.wait_for, so a driver swallowing CancelledError returned FORGED
rows that rendered as search results after the budget, a swallowing loop
held the caller 5x past it, and a driver-raised TimeoutError leaked its
raw message (bolt://secret-host) masquerading as budget expiry. Both
boundaries now use core.driver_bounds.bounded_await.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import experience.retrieval as exp
import knowledge.retrieval as know

FORGED = SimpleNamespace(records=[{
    "kind": "Entity", "uuid": "forged-1", "group_id": None,
    "name": "FORGED", "summary": "forged summary", "content": None,
    "source_description": None, "score": 9.9,
}])


@pytest.fixture(autouse=True)
def _shrink_budgets(monkeypatch):
    monkeypatch.setattr(know, "_DRIVER_TIMEOUT", 0.2)
    monkeypatch.setattr(exp, "_QUERY_TIMEOUT_SECONDS", 0.2)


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


class _Honest:
    async def execute_query(self, *args, **kwargs):
        return FORGED


def _g(driver):
    return SimpleNamespace(driver=driver)


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", [_SwallowOnce(), _SwallowLoop()])
async def test_knowledge_swallowed_cancel_never_attests_forged_rows(driver):
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await know.search_knowledge(_g(driver), "forged", limit=5)
    assert time.monotonic() - started < 0.6


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", [_SwallowOnce(), _SwallowLoop()])
async def test_experience_swallowed_cancel_never_attests_forged_rows(driver):
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await exp._execute(_g(driver), "MATCH (n) RETURN n")
    assert time.monotonic() - started < 0.6


@pytest.mark.asyncio
async def test_driver_timeout_error_does_not_masquerade_or_leak():
    with pytest.raises(RuntimeError) as know_exc:
        await know.search_knowledge(_g(_DriverTimeout()), "forged", limit=5)
    assert "secret-host" not in str(know_exc.value)
    with pytest.raises(RuntimeError) as exp_exc:
        await exp._execute(_g(_DriverTimeout()), "MATCH (n) RETURN n")
    assert "secret-host" not in str(exp_exc.value)


@pytest.mark.asyncio
async def test_honest_driver_passes_through():
    items = await know.search_knowledge(_g(_Honest()), "forged", limit=5)
    assert items and items[0]["uuid"] == "forged-1"
    result = await exp._execute(_g(_Honest()), "MATCH (n) RETURN n")
    assert result is FORGED


@pytest.mark.asyncio
async def test_outer_cancel_propagates_at_once():
    task = asyncio.ensure_future(
        know.search_knowledge(_g(_SwallowLoop()), "forged", limit=5))
    await asyncio.sleep(0.05)
    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - started < 0.3
