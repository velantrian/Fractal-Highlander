"""L1 consolidation: Mc-virama / Me / variation-selector twins.

Probed 2026-12-15: the nine Mc viramas and musical stems render as
nothing yet were absent from L1's invisible set, so "a1"+virama stood
beside "a1" as a second recent fact, "факт"+virama counted as a
second text, and the glyphs rode verbatim into the search query.
Me marks and variation selectors did the same in text/query.
Punctuation/symbol-only content ("...", "$") rendered/searched as a
phantom fact/query with no readable base.
"""

from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
COMBINING_TWINS = VIRAMAS + ["\u20dd", "\u20e3", "\ufe0f"]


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
@pytest.mark.parametrize("glyph", VIRAMAS)
async def test_l1_virama_id_twin_collapses(monkeypatch, glyph):
    _install(monkeypatch, [_ep("a1", "честный факт"),
                           _ep("a1" + glyph, "невидимый двойник")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert "двойник" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", COMBINING_TWINS)
async def test_l1_combining_text_twin_collapses(monkeypatch, glyph):
    _install(monkeypatch, [_ep("b1", "факт" + glyph), _ep("b2", "факт")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert glyph not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("glyph", COMBINING_TWINS)
async def test_l1_combining_glyph_not_sent_in_query(monkeypatch, glyph):
    capture = []
    _install(monkeypatch, [], capture)
    await l1.get_l1_context(NS(), "ctx" + glyph)
    assert capture == ["ctx"]


@pytest.mark.asyncio
@pytest.mark.parametrize("phantom", ["...", "///", "$", "+", "—"])
async def test_l1_phantom_query_refused(monkeypatch, phantom):
    capture = []
    _install(monkeypatch, [], capture)
    with pytest.raises(ValueError):
        await l1.get_l1_context(NS(), phantom)
    assert capture == []


@pytest.mark.asyncio
@pytest.mark.parametrize("phantom", ["...", "$", "—"])
async def test_l1_phantom_content_is_not_a_line(monkeypatch, phantom):
    _install(monkeypatch, [_ep("c1", phantom),
                           _ep("c2", phantom, name="имя эпизода")])
    out = await l1.get_l1_context(NS(), "ctx")
    assert out.count("•") == 1
    assert "имя эпизода" in out


@pytest.mark.asyncio
async def test_l1_visible_mc_and_honest_text_kept(monkeypatch):
    # Visible Devanagari Mc vowel sign, NFD café, emoji and $100 are
    # readable content, not twins to strip.
    _install(monkeypatch, [_ep("d1", "факт\u093e"),
                           _ep("d2", "cafe\u0301 за $100 ☀")])
    out = await l1.get_l1_context(NS(), "контекст")
    assert out.count("•") == 2
    assert "\u093e" in out
    assert "$100" in out
