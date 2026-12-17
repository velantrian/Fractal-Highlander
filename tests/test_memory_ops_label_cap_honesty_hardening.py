"""512-char label-cap cut honesty in memory_ops.search_memory.

Probed 2026-12-16: episode kind/source and edge subject/object/
relation over the 512-char label cap were shown as a silent prefix
(or blanked/fallback-substituted when the visible tail sat past the
cap) — no per-item flag and ``SearchResult.truncated`` stayed False,
so a tail qualifier past 512 read as absent. The cut now sets
``label_truncated`` on the item and flags the whole result partial
(context inherits it; the 200-char context render cap flags too).
Exactly-at-cap and honest short labels stay complete; a canonical
chat kind emitted whole is not a cut.
"""
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core.memory_ops import MemoryOps
from core.types import SearchResult
from tests.helpers.erasure import mock_admission  # noqa: F401

LONG = "k" * 600 + "TAILMARKER"  # > 512 chars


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


def _episode(**kw):
    data = dict(uuid="ep1", content="hello memory", name="E",
                group_id="personal", episode_kind="",
                source_description="x", created_at=None)
    data.update(kw)
    return _Obj(**data)


def _edge(**kw):
    data = dict(uuid="e1", fact="fact", name="REL", group_id="personal",
                subject="A", object="B", relationship_type="rel")
    data.update(kw)
    return _Obj(**data)


@pytest.mark.asyncio
async def test_episode_kind_label_cut_is_flagged():
    result = await _ops(_res(
        episodes=[_episode(episode_kind=LONG)],
        episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert len(item["episode_kind"]) == 512
    assert "TAILMARKER" not in item["episode_kind"]
    assert item["label_truncated"] is True
    assert item["text_truncated"] is False
    assert result.truncated is True


@pytest.mark.asyncio
async def test_episode_source_label_cut_is_flagged():
    result = await _ops(_res(
        episodes=[_episode(source_description="s" * 600 + "TAIL")],
        episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert len(item["source_description"]) == 512
    assert item["label_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_padded_source_blanked_by_cap_is_flagged():
    # Visible source past the cap: shown empty, still a cut, and the
    # chat classification itself must not evade via the padding.
    result = await _ops(_res(
        episodes=[_episode(source_description=" " * 600 + "chat")],
        episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert item["source_description"] == ""
    assert item["chat_derived"] is True
    assert item["label_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_canonical_padded_chat_kind_is_not_a_cut():
    # Kind is emitted canonical and whole; meaning is preserved, so
    # no label cut is claimed (unlike a prefix-shown long kind).
    result = await _ops(_res(
        episodes=[_episode(episode_kind=" " * 600 + "chat_turn")],
        episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert item["episode_kind"] == "chat_turn"
    assert item["label_truncated"] is False
    assert result.truncated is False


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["subject", "object", "relationship_type"])
async def test_edge_label_cut_is_flagged(field):
    result = await _ops(_res(
        edges=[_edge(**{field: LONG})], edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.edges[0]
    assert len(item[field]) == 512
    assert "TAILMARKER" not in item[field]
    assert item["label_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_edge_fallback_hiding_tail_past_cap_is_flagged():
    # Real subject past the cap, fallback shown: the hidden tail is
    # a cut even though the shown label itself is complete.
    result = await _ops(_res(
        edges=[_edge(subject=" " * 600 + "RealSubject",
                     source_name="Fallback")],
        edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.edges[0]
    assert item["subject"] == "Fallback"
    assert item["label_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_edge_short_blank_fallback_is_not_a_cut():
    result = await _ops(_res(
        edges=[_edge(subject="\u2800" * 3, source_name="A")],
        edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    item = result.edges[0]
    assert item["subject"] == "A"
    assert item["label_truncated"] is False
    assert result.truncated is False


@pytest.mark.asyncio
async def test_lying_len_subclass_label_cut_is_flagged():
    class LyingStr(str):
        def __len__(self):
            return 3

    result = await _ops(_res(
        edges=[_edge(subject=LyingStr("A" * 600))],
        edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.edges[0]["label_truncated"] is True
    assert result.truncated is True


@pytest.mark.asyncio
async def test_at_cap_and_short_labels_stay_complete():
    for kind, source in (("k" * 512, "s" * 512), ("knowledge", "docs")):
        result = await _ops(_res(
            episodes=[_episode(episode_kind=kind, source_description=source)],
            episode_reranker_scores=[0.9])
        ).search_memory("q", scopes=["personal"])
        assert result.episodes[0]["label_truncated"] is False
        assert result.truncated is False
    result = await _ops(_res(
        edges=[_edge(subject="A" * 512)], edge_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.edges[0]["label_truncated"] is False
    assert result.truncated is False


@pytest.mark.asyncio
async def test_entity_and_community_carry_unflagged_label_field():
    node = _Obj(uuid="n1", name="Name", summary="S", group_id="personal")
    comm = _Obj(uuid="c1", name="C", summary="S", group_id="personal")
    result = await _ops(_res(
        nodes=[node], node_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.entities[0]["label_truncated"] is False
    assert result.truncated is False
    result = await _ops(_res(
        communities=[comm], community_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"], retrieval_mode="global")
    assert result.communities[0]["label_truncated"] is False
    assert result.truncated is False


@pytest.mark.asyncio
async def test_context_of_label_cut_edge_is_partial(monkeypatch):
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    ctx = await _ops(_res(
        edges=[_edge(subject=LONG)], edge_reranker_scores=[0.9])
    ).build_context_for_query("q", scopes=["personal"], max_tokens=100_000)
    assert ctx.truncated is True
    assert "[Контекст обрезан" in ctx.text


@pytest.mark.asyncio
async def test_context_render_cap_cut_is_partial(monkeypatch):
    # 300-char subject passes the 512 label cap whole, but the
    # 200-char context render cap cuts it: not silent either.
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    ctx = await _ops(_res(
        edges=[_edge(subject="A" * 300)], edge_reranker_scores=[0.9])
    ).build_context_for_query("q", scopes=["personal"], max_tokens=100_000)
    assert ctx.truncated is True
    assert "[Контекст обрезан" in ctx.text


@pytest.mark.asyncio
async def test_context_honest_short_stays_complete(monkeypatch):
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    ctx = await _ops(_res(
        episodes=[_episode()], episode_reranker_scores=[0.9])
    ).build_context_for_query("q", scopes=["personal"], max_tokens=100_000)
    assert ctx.truncated is False
    assert "[Контекст обрезан" not in ctx.text


def test_search_result_carrier_upgrades_cut_items():
    # Direct construction cannot attest a cut item as complete.
    for flag in ("label_truncated", "text_truncated"):
        result = SearchResult(episodes=[{"uuid": "ep1", flag: True}])
        assert result.truncated is True
    result = SearchResult(edges=({"uuid": "e1", "label_truncated": True},))
    assert result.truncated is True
    # Exact True only: a truthy forgery does not mint partiality.
    result = SearchResult(episodes=[{"uuid": "ep1", "label_truncated": "yes"}])
    assert result.truncated is False
    result = SearchResult(episodes=[{"uuid": "ep1", "label_truncated": False}])
    assert result.truncated is False
