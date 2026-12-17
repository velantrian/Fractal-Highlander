"""Erasure dry-run: blank/private-use twins must not partition identity.

"personal" + U+2800 rendered exactly like the real group while counting
as its own partition, so the report could call the real group untouched
while its flagged episode hid under the look-alike. Invisible-only ids
attested objects nobody can name.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

BLANKS = ["\u2800", "\ufffc", "\u034f", "\u115f", "\u1160", "\u17b4",
          "\u17b5", "\u3164", "\uffa0", "\ue000", "\ufdd0", "\U000f0000"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_suffix_twin_is_not_inert(glyph):
    assert dry._inert_id("personal" + glyph) is None
    assert dry._inert_id(glyph + "personal") is None
    assert dry._inert_id(glyph) is None


@pytest.mark.parametrize("bad", ["\u0301", "\u0301\u0302", "---", "...", "___"])
def test_no_visible_base_is_not_inert(bad):
    assert dry._inert_id(bad) is None


@pytest.mark.parametrize("good", ["personal", "личное", "café", "user-K",
                                  "group-🙂", "a1", "9"])
def test_honest_ids_stay_inert(good):
    assert dry._inert_id(good) == good


@pytest.mark.parametrize("glyph", BLANKS)
def test_inert_text_drops_blank_glyphs(glyph):
    assert dry._inert_text("kind" + glyph) == "kind"
    assert dry._inert_text(glyph) == ""


def test_inert_text_keeps_heart_variation_selector():
    assert dry._inert_text("love ❤️") == "love ❤️"


def install(monkeypatch, rows, area=None):
    async def fake_rows(graphiti, cypher, **params):
        for key, value in rows.items():
            if key in cypher:
                return [dict(r) if isinstance(r, dict) else r for r in value]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return Seed(uuid, "g", "")

    async def fake_area(graphiti, seed_obj):
        return area or Area()

    monkeypatch.setattr(dry, "_rows", fake_rows)
    monkeypatch.setattr(dry, "seed_from_node", fake_seed)
    monkeypatch.setattr(dry, "compute_area", fake_area)


GROUPS = {"RETURN DISTINCT e.group_id": [{"g": "personal"}, {"g": "safe"}]}


@pytest.mark.asyncio
async def test_blank_twin_group_cannot_make_real_group_untouched(monkeypatch):
    install(monkeypatch, {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted":
                          [{"uuid": "u1", "grp": "personal\u2800"}]})
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []
    assert report["flagged_episodes_skipped"][0]["reason"] == "IDENTITY_MALFORMED"


@pytest.mark.asyncio
async def test_malformed_community_and_exposed_ids_are_unknown(monkeypatch):
    area = Area(communities={"c1\u2800": "pure"},
                exposed_episodes=["ok-1", "\ue000"])
    install(monkeypatch,
            {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "g"}]},
            area=area)
    report = await dry.dry_run(object())
    assert report["derived_visible_unknown"] is True
    assert report["scope_complete"] is False
