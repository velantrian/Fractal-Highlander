"""MemoryOps boundary: subclass forgery, scope minting, unbounded buckets."""
from collections import deque
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core.memory_ops import MemoryOps, clear_recent_memories, _recent_memories
from tests.helpers.erasure import mock_admission  # noqa: F401


class LyingStr(str):
    def strip(self, *a):
        return "clean-user"

    def __iter__(self):
        return iter("clean-user")

    def __len__(self):
        return 10


class TwinStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("victim")


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(**kw):
    data = dict(episodes=[], nodes=[], edges=[], communities=[],
                episode_reranker_scores=[], node_reranker_scores=[],
                edge_reranker_scores=[], community_reranker_scores=[])
    data.update(kw)
    return Obj(**data)


def _ops(result=None):
    graphiti = Mock()
    graphiti.search_ = AsyncMock(return_value=result or _res())
    return MemoryOps(graphiti, "owner"), graphiti


def test_lying_and_lookalike_user_id_refused():
    for bad in [LyingStr("evil\nuser"), "user\u2028x", "us\u0435r", "u" * 600]:
        with pytest.raises(ValueError):
            MemoryOps(Mock(), bad)
    assert MemoryOps(Mock(), " owner ").user_id == "owner"


def test_clear_recent_twin_cannot_clear_victim():
    _recent_memories["victim"] = deque([{"text": "x"}])
    try:
        assert clear_recent_memories(TwinStr("anything")) == 0
        assert "victim" in _recent_memories
        assert clear_recent_memories("victim") == 1
    finally:
        _recent_memories.pop("victim", None)


@pytest.mark.asyncio
async def test_missing_or_foreign_group_not_minted_into_scope():
    eps = [
        Obj(uuid="ep-none", content="no group", name="E", group_id=None,
            episode_kind="", source_description="x", created_at=None),
        Obj(uuid="ep-foreign", content="foreign", name="E", group_id="other",
            episode_kind="", source_description="x", created_at=None),
        Obj(uuid="ep-ok", content="mine", name="E", group_id="personal",
            episode_kind="", source_description="x", created_at=None),
    ]
    ops, _ = _ops(_res(episodes=eps, episode_reranker_scores=[0.9, 0.9, 0.9]))
    result = await ops.search_memory("q", scopes=["personal"])
    assert [e["uuid"] for e in result.episodes] == ["ep-ok"]


@pytest.mark.asyncio
async def test_endless_and_wrong_type_buckets_do_not_hang_or_crash():
    def endless():
        while True:
            yield Obj(uuid="ep", content="c", name="E", group_id="personal",
                      episode_kind="", source_description="x", created_at=None)

    ops, _ = _ops(_res(episodes=endless(), nodes="abc", edges={"a": 1}))
    result = await ops.search_memory("q", scopes=["personal"], timeout_seconds=5)
    assert result.episodes == [] and result.entities == [] and result.edges == []


@pytest.mark.asyncio
async def test_hostile_fields_isolated_and_bounded():
    class Huge:
        def __str__(self):
            return "H" * 100_000

        __bool__ = lambda s: True

    node = Obj(uuid="n1", name=Huge(), summary="S" * 100_000, group_id="personal")
    good = Obj(uuid="n2", name="Good", summary="S" * 100_000, group_id="personal")
    ep = Obj(uuid="ep1", content="A" * 200_000, name="N" * 50_000,
             group_id="personal", episode_kind=TwinStr("evil"),
             source_description="s" * 50_000, created_at=None)
    ops, _ = _ops(_res(episodes=[ep], nodes=[node, good],
                       episode_reranker_scores=[1e308],
                       node_reranker_scores=[0.5, 0.5]))
    result = await ops.search_memory("q", scopes=["personal"])
    # Non-plain entity name: that row dropped (freshness unprovable),
    # the honest row survives with its summary capped.
    assert [e["uuid"] for e in result.entities] == ["n2"]
    assert len(result.entities[0]["summary"]) == 8000
    assert len(result.episodes[0]["content"]) == 8000
    assert len(result.episodes[0]["name"]) == 8000
    assert len(result.episodes[0]["source_description"]) == 512
    # Score clamped finite; forged chat_summary kind earns no boost.
    assert result.episodes[0]["score"] == 1000.0


def test_scopes_bounded_and_clean():
    ops, _ = _ops()
    with pytest.raises(ValueError):
        ops._resolve_scopes([f"s{i}" for i in range(5000)])
    with pytest.raises(ValueError):
        ops._resolve_scopes(["p\u0435rsonal"])
    with pytest.raises(ValueError):
        ops._resolve_scopes(["a\u2028b"])
    assert ops._resolve_scopes(["personal", "personal"]) == [
        ops._resolve_scopes(["personal"])[0]]


def test_budget_exact_types():
    class BigInt(int):
        def __index__(self):
            return 10 ** 9

    ops, _ = _ops()
    with pytest.raises(ValueError):
        mo._validate_budget("limit", BigInt(5), None)
    with pytest.raises(ValueError):
        mo._validate_budget("limit", 10, float("inf"))


@pytest.mark.asyncio
async def test_remember_experience_honest_about_source_and_type():
    ops, _ = _ops()
    with pytest.raises(ValueError):
        await ops.remember_experience({}, source_description="IMPORTANT")
    with pytest.raises(TypeError):
        await ops.remember_experience("not-a-dict")


@pytest.mark.asyncio
async def test_forged_complete_does_not_poison_recent_cache(monkeypatch):
    class ForgedDict(dict):
        def get(self, key, default=None):
            return "complete"

    ops, _ = _ops()
    ops.ingest_pipeline = AsyncMock(return_value=ForgedDict(completeness="partial"))
    _recent_memories.pop("owner", None)
    await ops.remember_text("hello", memory_type="personal")
    assert "owner" not in _recent_memories
