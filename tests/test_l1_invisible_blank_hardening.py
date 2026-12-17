"""L1 consolidation: invisible/blank glyph twins and phantom lines.

Probed 2026-12-15: braille-blank / private-use Co / Hangul-filler /
object-replacement suffixes on an episode id rendered a visually
identical twin beside the honest row; the same glyphs (plus Cn,
U+3164, Khmer fillers, CGJ) in content made identical text count as
two facts; invisible-only and combining-only content rendered phantom
lines; an invisible-only user_context was sent as a real search query.
"""

from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1

BLANKS = ["\u2800", "\ue000", "\u0378", "\u3164", "\u115f", "\u1160",
          "\u17b4", "\u17b5", "\ufffc", "\uffa0", "\u034f"]


def _ep(uuid, content, **kw):
    row = {"uuid": uuid, "content": content,
           "created_at": datetime.now(timezone.utc).isoformat()}
    row.update(kw)
    return row


def _install(monkeypatch, episodes, capture=None):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            if capture is not None:
                capture.append(query)
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", BLANKS)
async def test_l1_invisible_id_twin_collapses(monkeypatch, glyph):
    _install(monkeypatch, [_ep("a1", "честный факт"),
                           _ep("a1" + glyph, "невидимый двойник")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert "двойник" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", BLANKS)
async def test_l1_invisible_text_twin_collapses(monkeypatch, glyph):
    _install(monkeypatch, [_ep("b1", "факт" + glyph), _ep("b2", "факт")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert glyph not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", BLANKS + ["\u0301"])
async def test_l1_invisible_only_content_is_not_a_line(monkeypatch, glyph):
    _install(monkeypatch, [_ep("c1", glyph * 3),
                           _ep("c2", glyph * 2, name="имя эпизода")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert "имя эпизода" in out


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", BLANKS + ["\u0301"])
async def test_l1_invisible_only_query_refused(monkeypatch, glyph):
    capture = []
    _install(monkeypatch, [], capture)
    with pytest.raises(ValueError):
        await l1.get_l1_context(NS(), glyph * 3)
    assert capture == []


@pytest.mark.asyncio
async def test_l1_visible_names_and_emoji_kept(monkeypatch):
    _install(monkeypatch, [_ep("😀1", "эмодзи факт"),
                           _ep("велан", "кириллица факт"),
                           _ep("cafe\u0301", "café факт")])
    out = await l1.get_l1_context(NS(), "контекст 😀")
    assert out.count("•") == 3
