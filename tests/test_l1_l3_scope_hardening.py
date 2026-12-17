"""L1/L3 scope honesty: group-bound profiles, no future dominance."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l1_consolidation as l1
import layers.l3_fractal as l3


@pytest.mark.asyncio
async def test_l3_get_is_group_scoped_and_created_inert(monkeypatch):
    seen = {}

    async def execute_query(query, **kwargs):
        seen.update(kwargs)
        seen["query"] = query
        return NS(records=[{"content": "профиль", "created_at": "2026\nFORGED " + "x" * 500, "origin_class": "agent_derived", "authoritative_fact": False, "provenance_id": "prov-1"}])

    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")
    out = await l3.get_l3_fractal_context(NS(driver=NS(execute_query=execute_query)), "Atlas")
    assert seen["group_id"] == "knowledge-group"
    assert "e.group_id=$group_id" in seen["query"]
    assert "\nFORGED" not in out and len(out) < 200


@pytest.mark.asyncio
async def test_l3_oversized_l2_refuses_partial_lineage(monkeypatch):
    monkeypatch.setattr(l3, "read_erasure_state", AsyncMock(return_value=(1, None)))
    monkeypatch.setattr(
        l3, "get_l2_semantic_context_with_sources",
        AsyncMock(return_value=("x" * 24_001, ["s1"])),
    )
    llm = AsyncMock(return_value="профиль")
    monkeypatch.setattr(l3, "llm_chat_response", llm)
    with pytest.raises(RuntimeError, match="partial lineage"):
        await l3.build_l3_profile(NS(), "Atlas", user_id="u1")
    llm.assert_not_awaited()


@pytest.mark.asyncio
async def test_l1_future_and_duplicate_episodes_excluded(monkeypatch):
    now = datetime.now(timezone.utc)
    episodes = [
        {"uuid": "future", "content": "из будущего", "created_at": (now + timedelta(days=30)).isoformat()},
        {"uuid": "a", "content": "свежее", "created_at": now.isoformat()},
        {"uuid": "a", "content": "свежее дубль", "created_at": now.isoformat()},
    ]

    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, *args, **kwargs):
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "из будущего" not in out
    assert out.count("свежее") == 1
