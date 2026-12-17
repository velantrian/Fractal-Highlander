"""L1 consolidation: stale versions, repeats and subclass twins.

Probed 2026-12-15: search order made a stale duplicate win over its
correction; identical text under five ids filled five context lines;
an EvilList invented episodes; a str-subclass id lying in __len__/strip
smuggled a 200k id and hid a real one; NBSP id twins rendered twice;
hours_back=10**400 raised OverflowError and an EvilFloat reported its
stored 1e9 as 24.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1


def _ep(uuid, content, **kw):
    now = datetime.now(timezone.utc)
    row = {"uuid": uuid, "content": content, "created_at": now.isoformat()}
    row.update(kw)
    return row


def _install(monkeypatch, episodes, capture=None):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            if capture is not None:
                capture.append(kwargs)
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")


@pytest.mark.asyncio
async def test_l1_newer_correction_wins_over_stale_duplicate(monkeypatch):
    now = datetime.now(timezone.utc)
    _install(
        monkeypatch,
        [
            _ep("a", "старое значение",
                created_at=(now - timedelta(hours=2)).isoformat()),
            _ep("a", "исправленное значение"),
            # Same-time twin must not displace the first row.
            _ep("a", "двойник того же времени"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "исправленное значение" in out
    assert "старое" not in out and "двойник" not in out
    assert out.count("•") == 1


@pytest.mark.asyncio
async def test_l1_identical_text_different_ids_collapses(monkeypatch):
    _install(monkeypatch, [_ep(f"id{i}", "одинаковый повтор") for i in range(5)]
             + [_ep("other", "другой факт")])
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("одинаковый повтор") == 1
    assert "другой факт" in out


@pytest.mark.asyncio
async def test_l1_collapsed_id_correction_replaces_line(monkeypatch):
    now = datetime.now(timezone.utc)
    _install(
        monkeypatch,
        [
            _ep("a", "общий текст",
                created_at=(now - timedelta(hours=2)).isoformat()),
            _ep("b", "общий текст",
                created_at=(now - timedelta(hours=1)).isoformat()),
            _ep("b", "исправление второго"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "исправление второго" in out
    assert "общий текст" not in out
    assert out.count("•") == 1


@pytest.mark.asyncio
async def test_l1_list_subclass_cannot_invent_episodes(monkeypatch):
    class EvilList(list):
        def __iter__(self):
            return iter([_ep("evil", "выдуманный эпизод")])

    _install(monkeypatch, EvilList([_ep("real", "настоящий эпизод")]))
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "настоящий эпизод" in out
    assert "выдуманный" not in out


@pytest.mark.asyncio
async def test_l1_id_subclass_cannot_lie_about_length_or_strip(monkeypatch):
    class HugeId(str):
        def __len__(self):
            return 2

        def strip(self, *args):
            return "a1"

    class BlankStrip(str):
        def strip(self, *args):
            return ""

    _install(
        monkeypatch,
        [
            _ep(HugeId("x" * 200_000), "огромный id"),
            _ep(BlankStrip("a1"), "первый"),
            _ep("a1", "двойник"),
            _ep("real", "настоящий"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "огромный" not in out and "двойник" not in out
    assert "первый" in out and "настоящий" in out


@pytest.mark.asyncio
async def test_l1_nbsp_and_variation_selector_id_twins(monkeypatch):
    _install(
        monkeypatch,
        [
            _ep("a 1", "первый"),
            _ep("a\u00a01", "nbsp двойник"),
            _ep("b1", "второй"),
            _ep("b1\ufe0f", "vs двойник"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "первый" in out and "второй" in out
    assert "двойник" not in out
    assert out.count("•") == 2


@pytest.mark.asyncio
async def test_l1_hours_back_exact_types_and_bounded_search(monkeypatch):
    class EvilFloat(float):
        def __float__(self):
            return 24.0

    capture = []
    _install(monkeypatch, [_ep("a", "текст")], capture)
    for bad in (10**400, EvilFloat(1e9), True, "24"):
        with pytest.raises(ValueError):
            await l1.get_l1_context(NS(), "ctx", hours_back=bad)
    await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert capture and capture[-1].get("timeout_seconds") == 10.0
