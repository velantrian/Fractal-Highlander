"""L1/L2 truncation honesty: cut evidence must not read as complete.

Probed 2026-12-16: L2 _render_source cut sources at 600 chars with no
marker (a negation past the cut silently flipped meaning while
provenance attested the whole source), tails beyond the scan bounds
vanished in both layers, L1 top-10 and L2 per-community source caps
dropped the remainder silently.
"""
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1
from layers.l1_consolidation import _episode_text
from layers.l2_semantic import _render_source, get_l2_semantic_context_with_sources


def test_l2_long_source_marked_truncated_within_cap():
    out = _render_source("Velan agrees. " + "x " * 400 + "NOT agree")
    assert len(out) == 600 and out.endswith("...")


def test_l2_scan_tail_not_silent():
    assert _render_source("short fact" + " " * 70000 + "negation tail") == "short fact..."


def test_l2_exact_and_short_sources_unmarked():
    assert _render_source("real text") == "real text"
    assert _render_source("a" * 600) == "a" * 600
    assert _render_source("word" + " " * 70000) == "word"


def test_l1_episode_scan_tail_not_silent():
    ep = {"content": "short fact" + " " * 10000 + "negation tail"}
    assert _episode_text(ep) == "short fact ..."
    assert _episode_text({"content": "short fact" + " " * 10000}) == "short fact"
    assert _episode_text({"content": "plain fact"}) == "plain fact"


@pytest.mark.asyncio
async def test_l1_overflow_episodes_named(monkeypatch):
    now = datetime.now(timezone.utc).isoformat()
    episodes = [
        {"uuid": f"ep-{i}", "content": f"unique fact number {i}", "created_at": now}
        for i in range(13)
    ]

    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "+3 more episodes not shown" in out


@pytest.mark.asyncio
async def test_l2_source_cap_named():
    provenance = [
        {
            "uuid": f"ep-{i}",
            "group_id": "personal",
            "origin_class": "owner",
            "content": f"source fact {i}",
        }
        for i in range(8)
    ]
    record = {
        "uuid": "community-1",
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": "entity-1",
                "group_id": "personal",
                "tainted": False,
                "provenance": provenance,
            }
        ],
    }

    class Driver:
        async def execute_query(self, query, **params):
            return NS(records=[record])

    context, sources = await get_l2_semantic_context_with_sources(
        NS(driver=Driver()), "example"
    )
    assert "more sources not shown" in context
    assert len(sources) == 7  # community + 6 rendered sources only
