"""L1 truncated-search honesty: a cut search must not read complete.

Probed 2026-12-16 (HOLES=4): get_l1_context ignored
SearchResult.truncated, so a truncated search rendered as complete
recent context, a truncated empty search claimed "No recent matching
episodes found.", a truthy non-bool (1) and a raising truncated
property were both read as completeness.
"""
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1

NOW = datetime.now(timezone.utc).isoformat()
EP = {"uuid": "ep-1", "content": "real fact", "created_at": NOW}


async def _run(monkeypatch, result):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            return result

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    return await l1.get_l1_context(NS(), "ctx", hours_back=24)


@pytest.mark.asyncio
async def test_truncated_with_episode_named_partial(monkeypatch):
    out = await _run(monkeypatch, NS(
        episodes=[EP], failed_scopes=[], truncated=True))
    assert "real fact" in out
    assert "Partial recent context" in out and "truncated" in out


@pytest.mark.asyncio
async def test_truncated_empty_not_claimed_absent(monkeypatch):
    out = await _run(monkeypatch, NS(
        episodes=[], failed_scopes=[], truncated=True))
    assert "part that could be searched" in out
    assert "No recent matching episodes found." not in out
    assert "Partial recent context" in out


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [1, "yes", None, 0])
async def test_non_bool_truncated_not_completeness(monkeypatch, value):
    out = await _run(monkeypatch, NS(
        episodes=[EP], failed_scopes=[], truncated=value))
    assert "Partial recent context" in out
    assert "search status unreadable" in out


@pytest.mark.asyncio
async def test_raising_truncated_property_named_partial(monkeypatch):
    class Bad:
        episodes = [EP]
        failed_scopes = []

        @property
        def truncated(self):
            raise RuntimeError("boom")

    out = await _run(monkeypatch, Bad())
    assert "real fact" in out
    assert "search status unreadable" in out


@pytest.mark.asyncio
async def test_complete_and_legacy_stay_plain(monkeypatch):
    out = await _run(monkeypatch, NS(
        episodes=[EP], failed_scopes=[], truncated=False))
    assert "real fact" in out and "Partial" not in out
    out = await _run(monkeypatch, NS(episodes=[EP], failed_scopes=[]))
    assert "real fact" in out and "Partial" not in out
    out = await _run(monkeypatch, NS(
        episodes=[], failed_scopes=[], truncated=False))
    assert "No recent matching episodes found." in out
    assert "Partial" not in out


@pytest.mark.asyncio
async def test_truncated_and_failed_scope_both_named_once(monkeypatch):
    out = await _run(monkeypatch, NS(
        episodes=[EP], failed_scopes=["personal"], truncated=True))
    assert "personal" in out and "truncated" in out
    assert out.count("Partial recent context") == 1
