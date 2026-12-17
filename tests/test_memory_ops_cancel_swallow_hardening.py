"""memory_ops retrieval boundaries must actually be bounded.

Probed 2026-12-16: search_one, the admission gate and recall telemetry
used ``asyncio.wait_for``. A scope swallowing ``CancelledError``
attested a forged result as a successful scope (not a failed one), and
an admission call doing the same attested a forged admission at the
0.2s budget or a late one after 1.01s -- erased/stale candidates could
pass the erasure/freshness gate on a verdict that never arrived in
time. All three now use ``core.driver_bounds.bounded_await``; the
abandoned call is discarded, never attested.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import memory_ops as mo


async def _forge():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return "FORGED"


async def _hang_bounded():
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return "LATE"


def _ops():
    ops = object.__new__(mo.MemoryOps)
    ops.graphiti = SimpleNamespace()
    ops.user_id = "velan"
    return ops


def _empty_scope_result():
    return SimpleNamespace(
        episodes=[], entities=[], edges=[], communities=[],
        episode_scores=[], entity_scores=[], edge_scores=[],
        community_scores=[])


@pytest.mark.parametrize("fn", [_forge, _hang_bounded])
def test_forged_scope_is_failed_scope_not_success(fn):
    ops = _ops()

    async def fake_scope(query, scope, filt):
        return await fn()

    ops._search_scope = fake_scope
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out for all"):
        asyncio.run(ops.search_memory(
            "hello world", scopes=["velan"], timeout_seconds=0.2))
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("fn", [_forge, _hang_bounded])
def test_forged_admission_never_attests(fn, monkeypatch):
    ops = _ops()

    async def fake_scope(query, scope, filt):
        return _empty_scope_result()

    ops._search_scope = fake_scope

    async def fake_admit(graphiti, candidates):
        return await fn()

    monkeypatch.setattr(mo, "admit_search_candidates", fake_admit)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="admission exceeded"):
        asyncio.run(ops.search_memory(
            "hello world", scopes=["velan"], timeout_seconds=0.2))
    assert time.monotonic() - start < 2


def test_honest_search_still_works(monkeypatch):
    ops = _ops()

    async def fake_scope(query, scope, filt):
        return _empty_scope_result()

    ops._search_scope = fake_scope

    async def fake_admit(graphiti, candidates):
        return set()

    monkeypatch.setattr(mo, "admit_search_candidates", fake_admit)
    result = asyncio.run(ops.search_memory(
        "hello world", scopes=["velan"], timeout_seconds=5))
    assert result.failed_scopes == []
    assert result.episodes == []
