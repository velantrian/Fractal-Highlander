"""A slow scope/telemetry must degrade recall, not veto fast scopes."""

import asyncio
import time
from types import SimpleNamespace

import pytest

import core.memory_ops as memory_ops_module
from core.memory_ops import MemoryOps
from tests.helpers.erasure import mock_admission  # noqa: F401


def _result(scope):
    return SimpleNamespace(
        episodes=[], episode_reranker_scores=[],
        nodes=[SimpleNamespace(uuid=f"node-{scope}", name="Entity", summary="ok", group_id=scope)],
        node_reranker_scores=[0.9],
        edges=[], edge_reranker_scores=[],
        communities=[], community_reranker_scores=[],
    )


class _SlowScopeGraphiti:
    async def search_(self, **kwargs):
        scope = kwargs["group_ids"][0]
        if scope == "personal":
            await asyncio.sleep(0.3)
        return _result(scope)


class _FastGraphiti:
    async def search_(self, **kwargs):
        return _result(kwargs["group_ids"][0])


def test_slow_scope_degrades_to_partial_instead_of_losing_fast_scope():
    memory = MemoryOps(_SlowScopeGraphiti(), "owner")
    started = time.perf_counter()
    context = asyncio.run(memory.build_context_for_query(
        "important context", scopes=["personal", "knowledge"], timeout_seconds=0.1))
    elapsed = time.perf_counter() - started
    assert "Entity" in context.text
    assert context.failed_scopes == ["personal"]
    assert elapsed < 0.25  # did not wait for the 0.3s scope


def test_all_scopes_timing_out_raises_timeout_not_empty():
    memory = MemoryOps(_SlowScopeGraphiti(), "owner")
    with pytest.raises(TimeoutError, match="timed out for all"):
        asyncio.run(memory.search_memory(
            "important context", scopes=["personal"], timeout_seconds=0.05))


def test_slow_telemetry_cannot_cancel_ready_context(monkeypatch):
    async def slow_record(*_args, **_kwargs):
        await asyncio.sleep(0.3)
        return {}

    monkeypatch.setattr(memory_ops_module, "record_recall", slow_record)
    memory = MemoryOps(_FastGraphiti(), "owner")
    started = time.perf_counter()
    context = asyncio.run(memory.build_context_for_query(
        "important context", scopes=["knowledge"], timeout_seconds=0.1))
    assert "Entity" in context.text
    assert time.perf_counter() - started < 0.25


def test_slow_admission_raises_instead_of_returning_unadmitted(monkeypatch):
    async def slow_admit(_graphiti, candidates):
        await asyncio.sleep(0.3)
        return {(item["type"], item["uuid"], item["group_id"]) for item in candidates}

    monkeypatch.setattr(memory_ops_module, "admit_search_candidates", slow_admit)
    memory = MemoryOps(_FastGraphiti(), "owner")
    with pytest.raises(TimeoutError):
        asyncio.run(memory.search_memory(
            "important context", scopes=["knowledge"], timeout_seconds=0.05))


def test_non_positive_timeout_rejected():
    memory = MemoryOps(_FastGraphiti(), "owner")
    with pytest.raises(ValueError, match="timeout_seconds"):
        asyncio.run(memory.search_memory("q", scopes=["knowledge"], timeout_seconds=0))
    with pytest.raises(ValueError, match="timeout_seconds"):
        asyncio.run(memory.build_context_for_query("q", scopes=["knowledge"], timeout_seconds=-1))
