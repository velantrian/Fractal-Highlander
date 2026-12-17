"""Cancel-swallowing driver must not attest forged quality/search results.

2026-12-16 probe: queries/quality_check (ensure_ready + node/edge counts)
and queries/search_strategies._bounded used plain asyncio.wait_for, so a
driver swallowing CancelledError attested forged counts (777 nodes) at the
budget and late counts 5x past it; a driver-raised TimeoutError leaked its
raw message (bolt://secret-host) masquerading as budget expiry in
quality_check and masqueraded as budget expiry in search_strategies; a
self-cancel masqueraded as outer cancellation in both. All boundaries now
use core.driver_bounds.bounded_await.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import queries.quality_check as qc
import queries.search_strategies as ss

FORGED = SimpleNamespace(records=[
    {"labels": ["Forged"], "state": "visible", "cnt": 777}])


@pytest.fixture(autouse=True)
def _shrink_budgets(monkeypatch):
    monkeypatch.setattr(qc, "QUERY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(ss, "_SEARCH_TIMEOUT_SECONDS", 0.2)


def _client(driver):
    graphiti = SimpleNamespace(driver=driver)
    return SimpleNamespace(
        ensure_ready=lambda: _ready(graphiti))


async def _ready(graphiti):
    return graphiti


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
        return SimpleNamespace(records=[
            {"labels": ["Entity"], "state": "visible", "cnt": 3}])


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", [_SwallowOnce(), _SwallowLoop()])
async def test_quality_check_forged_counts_never_attested(monkeypatch, driver):
    monkeypatch.setattr(qc, "get_graphiti_client", lambda: _client(driver))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await qc.check_graph_quality(return_data=True)
    assert time.monotonic() - started < 0.9


@pytest.mark.asyncio
async def test_quality_check_driver_timeout_not_budget_expiry(monkeypatch):
    monkeypatch.setattr(
        qc, "get_graphiti_client", lambda: _client(_DriverTimeout()))
    with pytest.raises(RuntimeError) as excinfo:
        await qc.check_graph_quality(return_data=True)
    assert "secret-host" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_quality_check_self_cancel_not_outer_cancel(monkeypatch):
    monkeypatch.setattr(
        qc, "get_graphiti_client", lambda: _client(_SelfCancel()))
    with pytest.raises(RuntimeError):
        await qc.check_graph_quality(return_data=True)


@pytest.mark.asyncio
async def test_quality_check_honest_counts_pass_through(monkeypatch):
    monkeypatch.setattr(qc, "get_graphiti_client", lambda: _client(_Honest()))
    summary = await qc.check_graph_quality(return_data=True)
    assert summary["total_nodes"] == 3
    assert summary["total_edges"] == 3


async def _ss_forge():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return "FORGED"


async def _ss_late():
    for _ in range(20):  # finite so teardown can reap it
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return "LATE"


@pytest.mark.asyncio
@pytest.mark.parametrize("coro_fn", [_ss_forge, _ss_late])
async def test_search_forged_results_never_attested(coro_fn):
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="exceeded its time budget"):
        await ss._bounded(coro_fn())
    assert time.monotonic() - started < 0.9


@pytest.mark.asyncio
async def test_search_driver_timeout_not_budget_expiry():
    async def boom():
        raise TimeoutError("bolt://secret-host timed out")

    with pytest.raises(RuntimeError) as excinfo:
        await ss._bounded(boom())
    assert "secret-host" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_search_self_cancel_not_outer_cancel():
    async def boom():
        raise asyncio.CancelledError()

    with pytest.raises(RuntimeError):
        await ss._bounded(boom())


@pytest.mark.asyncio
async def test_search_outer_cancel_propagates():
    task = asyncio.ensure_future(ss._bounded(asyncio.sleep(10)))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
