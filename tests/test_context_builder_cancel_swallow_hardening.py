"""Cancel-swallowing driver must not attest forged/late context.

2026-12-16 probe: queries/context_builder used asyncio.wait_for for
search, bulk fetch and session fetch. A driver swallowing
CancelledError attested forged edges/records at the budget and late
ones at 7x it as trusted agent context; a self-cancelling search
escaped as outer cancellation. bounded_await discards the abandoned
reply; expiry and self-cancel degrade to honest no-context (None),
outer cancellation still propagates.
"""
import asyncio
import time

import pytest

import queries.context_builder as cb
from queries.context_builder import build_agent_context
from tests.test_context_builder import (
    DummyEdge,
    DummyGraphiti,
    DummyRecord,
    DummyResult,
    DummySearchResult,
)


@pytest.fixture(autouse=True)
def _small_budgets(monkeypatch):
    monkeypatch.setattr(cb, "_SEARCH_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(cb, "_FETCH_TIMEOUT_SECONDS", 0.2)


def _rec(uuid):
    return DummyRecord({
        "uuid": uuid, "labels": ["Entity"], "name": "FORGED",
        "summary": "forged summary", "content": None,
        "episode_body": None, "deleted": False,
        "erasure_quarantined": False, "erasure_quarantine": None,
        "group_id": "personal",
    })


async def _swallow_then(value, loops=1):
    for _ in range(loops):
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            pass
    return value


class _ForgeSearch(DummyGraphiti):
    async def search_(self, **kw):
        return await _swallow_then(
            DummySearchResult(edges=[DummyEdge("src", "tgt")]))


class _LateSearch(DummyGraphiti):
    async def search_(self, **kw):
        return await _swallow_then(
            DummySearchResult(edges=[DummyEdge("src", "tgt")]), loops=5)


class _SelfCancelSearch(DummyGraphiti):
    async def search_(self, **kw):
        raise asyncio.CancelledError()


class _ForgeFetch(DummyGraphiti):
    def __init__(self):
        class Driver:
            def execute_query(self, q, **kw):
                return _swallow_then(DummyResult([_rec("src"), _rec("tgt")]))
        self.driver = Driver()


class _ForgeSession(DummyGraphiti):
    def __init__(self):
        class Driver:
            def session(self):
                class Session:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *a):
                        pass

                    async def run(self, q, **kw):
                        class Res:
                            async def list(self):
                                return await _swallow_then(
                                    [_rec("src"), _rec("tgt")])
                        return Res()
                return Session()
        self.driver = Driver()


@pytest.mark.asyncio
@pytest.mark.parametrize("graphiti", [
    _ForgeSearch(), _ForgeFetch(), _ForgeSession(),
])
async def test_forged_reply_after_budget_not_attested(graphiti):
    start = time.monotonic()
    assert await build_agent_context(graphiti, "velan") is None
    assert time.monotonic() - start < 0.6


@pytest.mark.asyncio
async def test_late_search_reply_discarded_within_budget():
    start = time.monotonic()
    assert await build_agent_context(_LateSearch(), "velan") is None
    assert time.monotonic() - start < 0.6


@pytest.mark.asyncio
async def test_self_cancel_degrades_to_no_context():
    assert await build_agent_context(_SelfCancelSearch(), "velan") is None


@pytest.mark.asyncio
async def test_outer_cancel_still_propagates():
    class Hang(DummyGraphiti):
        async def search_(self, **kw):
            await asyncio.sleep(10)

    task = asyncio.ensure_future(build_agent_context(Hang(), "velan"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_honest_context_still_builds():
    out = await build_agent_context(DummyGraphiti(), "velan")
    assert out is not None and "RELATES_TO" in out
