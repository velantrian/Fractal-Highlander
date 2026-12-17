"""L1 partial-context honesty: incomplete search must not read complete.

Probed 2026-12-16: get_l1_context ignored SearchResult.failed_scopes
(a timed-out scope rendered as complete recent context; an empty
partial search claimed no recent episodes exist), a driver iterator
dying mid-stream and the 10k scan cap were silent, and an unreadable
episode list claimed "No recent matching episodes found."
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
async def test_failed_scope_named_partial(monkeypatch):
    out = await _run(monkeypatch, NS(episodes=[EP], failed_scopes=["personal"]))
    assert "real fact" in out
    assert "Partial recent context" in out and "personal" in out


@pytest.mark.asyncio
async def test_failed_scope_empty_not_claimed_absent(monkeypatch):
    out = await _run(monkeypatch, NS(episodes=[], failed_scopes=["personal"]))
    assert "part that could be searched" in out
    assert "Partial recent context" in out


@pytest.mark.asyncio
async def test_complete_empty_stays_plain(monkeypatch):
    out = await _run(monkeypatch, NS(episodes=[], failed_scopes=[]))
    assert "No recent matching episodes found." in out
    assert "Partial" not in out


@pytest.mark.asyncio
async def test_dying_iterator_named_partial(monkeypatch):
    def dying():
        yield EP
        raise RuntimeError("driver died")

    out = await _run(monkeypatch, NS(episodes=dying(), failed_scopes=[]))
    assert "real fact" in out and "stream ended early" in out


@pytest.mark.asyncio
async def test_scan_cap_probe(monkeypatch):
    eps = [{"uuid": f"e{i}", "content": f"fact {i}", "created_at": NOW}
           for i in range(l1._MAX_SCAN + 1)]
    out = await _run(monkeypatch, NS(episodes=eps, failed_scopes=[]))
    assert "beyond scan limit" in out
    out = await _run(monkeypatch, NS(episodes=eps[:-1], failed_scopes=[]))
    assert "beyond scan limit" not in out and "Partial" not in out


@pytest.mark.asyncio
async def test_unreadable_episodes_not_claimed_absent(monkeypatch):
    class Bad:
        failed_scopes = []

        @property
        def episodes(self):
            raise RuntimeError("boom")

    out = await _run(monkeypatch, Bad())
    assert "part that could be searched" in out
    assert "episode list unreadable" in out


@pytest.mark.asyncio
async def test_hostile_failed_scopes_sanitised(monkeypatch):
    out = await _run(monkeypatch, NS(
        episodes=[EP], failed_scopes=["per\x00sonal\nINJECT", 123, "x" * 500]))
    assert "Partial recent context" in out
    assert "\x00" not in out and "INJECT" not in out.splitlines()[2]
