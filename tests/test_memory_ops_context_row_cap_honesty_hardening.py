"""Context row-cap honesty in memory_ops.build_context_for_query.

Probed 2026-12-16: per-section row caps (4 episodes / 5 entities /
8 edges / 3 communities) dropped renderable rows silently —
``ContextResult.truncated`` stayed False, so the capped row set read
as everything that matched. A dropped renderable row now flags the
context partial; exactly-at-cap and extra non-renderable rows
(chat-filtered episode, blank entity) stay complete, and a
non-renderable row no longer consumes a cap slot.
"""
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core.memory_ops import MemoryOps
from tests.helpers.erasure import mock_admission  # noqa: F401


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(**kw):
    data = dict(episodes=[], nodes=[], edges=[], communities=[],
                episode_reranker_scores=[], node_reranker_scores=[],
                edge_reranker_scores=[], community_reranker_scores=[])
    data.update(kw)
    return _Obj(**data)


def _ops(result):
    graphiti = Mock()
    graphiti.search_ = AsyncMock(return_value=result)
    return MemoryOps(graphiti, "owner")


def _episodes(n, **kw):
    out = []
    for i in range(n):
        data = dict(uuid=f"ep{i}", content=f"memory {i}", name="E",
                    group_id="personal", episode_kind="",
                    source_description="x", created_at=None)
        data.update(kw)
        out.append(_Obj(**data))
    return out


async def _ctx(monkeypatch, result, **kw):
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    return await _ops(result).build_context_for_query(
        "q", scopes=["personal"], max_tokens=100_000, **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("n,shown,truncated", [(4, 4, False), (5, 4, True)])
async def test_episode_row_cap(monkeypatch, n, shown, truncated):
    ctx = await _ctx(monkeypatch, _res(
        episodes=_episodes(n), episode_reranker_scores=[0.9] * n))
    assert ctx.sources["episodes"] == shown
    assert ctx.truncated is truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("n,shown,truncated", [(5, 5, False), (6, 5, True)])
async def test_entity_row_cap(monkeypatch, n, shown, truncated):
    nodes = [_Obj(uuid=f"n{i}", name=f"Entity{i}", summary="s",
                  group_id="personal") for i in range(n)]
    ctx = await _ctx(monkeypatch, _res(
        nodes=nodes, node_reranker_scores=[0.9] * n))
    assert ctx.sources["entities"] == shown
    assert ctx.truncated is truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("n,shown,truncated", [(8, 8, False), (9, 8, True)])
async def test_edge_row_cap(monkeypatch, n, shown, truncated):
    edges = [_Obj(uuid=f"e{i}", fact=f"fact{i}", name="REL",
                  group_id="personal", subject=f"A{i}", object="B",
                  relationship_type="rel") for i in range(n)]
    ctx = await _ctx(monkeypatch, _res(
        edges=edges, edge_reranker_scores=[0.9] * n))
    assert ctx.sources["edges"] == shown
    assert ctx.truncated is truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("n,shown,truncated", [(3, 3, False), (4, 3, True)])
async def test_community_row_cap(monkeypatch, n, shown, truncated):
    comms = [_Obj(uuid=f"c{i}", name=f"Comm{i}", summary="s",
                  group_id="personal") for i in range(n)]
    ctx = await _ctx(monkeypatch, _res(
        communities=comms, community_reranker_scores=[0.9] * n),
        retrieval_mode="global")
    assert ctx.sources["communities"] == shown
    assert ctx.truncated is truncated


@pytest.mark.asyncio
async def test_extra_chat_episode_is_not_a_row_cap_cut(monkeypatch):
    # Chat-filtered rows are excluded by policy, not dropped by the
    # cap: 4 shown + 1 chat extra stays complete.
    eps = _episodes(4) + _episodes(1, episode_kind="chat_turn")
    eps[4].uuid = "ep-chat"
    ctx = await _ctx(monkeypatch, _res(
        episodes=eps, episode_reranker_scores=[0.9] * 5))
    assert ctx.sources["episodes"] == 4
    assert ctx.truncated is False


@pytest.mark.asyncio
async def test_blank_entity_does_not_consume_cap_slot(monkeypatch):
    nodes = [_Obj(uuid="n-blank", name="", summary="",
                  group_id="personal")] + [
        _Obj(uuid=f"n{i}", name=f"Entity{i}", summary="s",
             group_id="personal") for i in range(5)]
    ctx = await _ctx(monkeypatch, _res(
        nodes=nodes, node_reranker_scores=[0.9] * 6))
    assert ctx.sources["entities"] == 5
    assert ctx.truncated is False
