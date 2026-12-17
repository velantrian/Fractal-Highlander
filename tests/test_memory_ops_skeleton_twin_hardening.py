"""MemoryOps search skeleton-twin hardening.

Stored uuids merged under exact keys, so visual twins ("l1"/"I1",
"O0"/"00", "ace"/all-Cyrillic "асе", case twins) were attested as
two independent sources in one search result (probed 2026-12-16).
Merge now keys on the same skeleton identity as Observer/
access_gate/config/gateway; stored spelling stays verbatim.
"""
from unittest.mock import AsyncMock, Mock

import pytest

from core.memory_ops import MemoryOps
from tests.helpers.erasure import mock_admission  # noqa: F401


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(**kw):
    data = dict(episodes=[], nodes=[], edges=[], communities=[],
                episode_reranker_scores=[], node_reranker_scores=[],
                edge_reranker_scores=[], community_reranker_scores=[])
    data.update(kw)
    return Obj(**data)


def _ep(uuid, **kw):
    base = dict(uuid=uuid, group_id="knowledge", content="hello fact",
                summary="", episode_kind="", source_description="",
                name="Ep", created_at=None)
    base.update(kw)
    return Obj(**base)


def _ops(result):
    graphiti = Mock()
    graphiti.search_ = AsyncMock(return_value=result)
    return MemoryOps(graphiti, "owner")


TWIN_PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("log1", "logl"), ("data_o", "data_0"),
    ("B1", "В1"), ("H1", "Η1"), ("U1", "u1"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", TWIN_PAIRS)
async def test_episode_skeleton_twins_merge_to_one_source(a, b):
    ops = _ops(_res(episodes=[_ep(a), _ep(b)],
                    episode_reranker_scores=[0.9, 0.9]))
    result = await ops.search_memory("hello", scopes=["knowledge"])
    assert [e["uuid"] for e in result.episodes] == [a]


@pytest.mark.asyncio
async def test_twin_with_better_score_wins_verbatim():
    ops = _ops(_res(episodes=[_ep("l1"), _ep("I1")],
                    episode_reranker_scores=[0.5, 0.9]))
    result = await ops.search_memory("hello", scopes=["knowledge"])
    assert [e["uuid"] for e in result.episodes] == ["I1"]


@pytest.mark.asyncio
async def test_entity_edge_community_twins_merge():
    node = lambda u: Obj(uuid=u, group_id="knowledge", name="N", summary="S")
    edge = lambda u: Obj(uuid=u, group_id="knowledge", fact="f", name="r",
                         subject="a", object="b", relationship_type="r")
    comm = lambda u: Obj(uuid=u, group_id="knowledge", name="C", summary="S")
    ops = _ops(_res(
        nodes=[node("l1"), node("I1")], node_reranker_scores=[0.9, 0.9],
        edges=[edge("O0"), edge("00")], edge_reranker_scores=[0.9, 0.9],
        communities=[comm("ace"), comm("асе")],
        community_reranker_scores=[0.9, 0.9]))
    result = await ops.search_memory("hello", scopes=["knowledge"])
    assert [e["uuid"] for e in result.entities] == ["l1"]
    assert [e["uuid"] for e in result.edges] == ["O0"]
    # Communities surface in global mode; twins merge there too.
    result = await ops.search_memory(
        "hello", scopes=["knowledge"], retrieval_mode="global")
    assert [e["uuid"] for e in result.communities] == ["ace"]


@pytest.mark.asyncio
async def test_distinct_and_singleton_ids_kept():
    ops = _ops(_res(
        episodes=[_ep(u) for u in ("alpha", "beta", "l1", "s5", "z2", "b8")],
        episode_reranker_scores=[0.9] * 6))
    result = await ops.search_memory("hello", scopes=["knowledge"])
    assert sorted(e["uuid"] for e in result.episodes) == \
        ["alpha", "b8", "beta", "l1", "s5", "z2"]
