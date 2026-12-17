"""Per-item display-cap cut honesty in memory_ops.search_memory.

Probed 2026-12-16: an episode/entity/edge whose stored text exceeded
the 8000-char display cap was shown as a silent prefix — no per-item
flag and ``SearchResult.truncated`` stayed False, so a tail correction
or negation past the cap read as absent and the search attested itself
complete. The cut now sets ``text_truncated`` on the item and flags
the whole result partial; exactly-at-cap stays complete.
"""
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core.memory_ops import MemoryOps
from tests.helpers.erasure import mock_admission  # noqa: F401

LONG = "word " * 3000 + "TAILMARKER"  # > 8000 chars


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


def _episode(content, name="E"):
    return _Obj(uuid="ep1", content=content, name=name, group_id="personal",
                episode_kind="", source_description="x", created_at=None)


@pytest.mark.asyncio
async def test_episode_display_cut_is_flagged():
    result = await _ops(_res(
        episodes=[_episode(LONG)], episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert len(item["content"]) == 8000 and "TAILMARKER" not in item["content"]
    assert item["text_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_episode_name_display_cut_is_flagged():
    result = await _ops(_res(
        episodes=[_episode("short", name=LONG)], episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.episodes[0]["text_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_entity_and_edge_display_cut_is_flagged():
    node = _Obj(uuid="n1", name="Name", summary=LONG, group_id="personal")
    result = await _ops(_res(
        nodes=[node], node_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.entities[0]["text_truncated"] is True
    assert result.truncated is True

    edge = _Obj(uuid="e1", fact=LONG, name="REL", group_id="personal",
                subject="A", object="B", relationship_type="REL")
    result = await _ops(_res(
        edges=[edge], edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.edges[0]["text_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_community_display_cut_is_flagged():
    comm = _Obj(uuid="c1", name="C", summary=LONG, group_id="personal")
    result = await _ops(_res(
        communities=[comm], community_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"], retrieval_mode="global")
    assert result.communities[0]["text_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_at_cap_and_short_text_stay_complete():
    for content in ("x" * 8000, "hello memory"):
        result = await _ops(_res(
            episodes=[_episode(content)], episode_reranker_scores=[0.9])
        ).search_memory("q", scopes=["personal"])
        assert result.episodes[0]["text_truncated"] is False
        assert result.truncated is False


@pytest.mark.asyncio
async def test_context_of_cut_episode_is_partial(monkeypatch):
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    ctx = await _ops(_res(
        episodes=[_episode(LONG)], episode_reranker_scores=[0.9])
    ).build_context_for_query("q", scopes=["personal"], max_tokens=100_000)
    assert ctx.truncated is True
    assert "[Контекст обрезан" in ctx.text
