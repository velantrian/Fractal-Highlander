"""NFKC-expansion speed in retrieval planning (fast-answer path).

plan_retrieval caps the raw query at 200_000 chars, but NFKC can
expand one char ~18x (U+FDFA), and _normalize_query then walked the
expanded text with a per-char Python loop (category + variation
selector check + append per char): an allowed 200k query took ~2.1s
just to choose a retrieval mode. The drop/space decision depends
only on the character itself, so it must be made once per unique
char and applied with str.translate (erasure_guard precedent),
preserving the exact semantics: blank/Mc-virama/format-Mn/Co/Cn/Me/
variation-selector glyphs drop, other Cf becomes a space (blank
wins over Cf), honest text is unchanged.
"""

from __future__ import annotations

import unicodedata

import core.graphrag_policy as gp
from core.graphrag_policy import _normalize_query, plan_retrieval


def test_normalize_decides_per_unique_char_not_per_expanded_char(monkeypatch):
    calls = []
    real_category = unicodedata.category

    def counting_category(ch):
        calls.append(ch)
        return real_category(ch)

    monkeypatch.setattr(gp.unicodedata, "category", counting_category)
    # 20k chars expanding to ~360k; only a handful of unique glyphs.
    result = _normalize_query("\ufdfa" * 20_000 + " темы")
    assert result.endswith("темы")
    assert len(calls) <= 64, f"category called {len(calls)} times"


def test_expanded_query_still_plans_local():
    plan = plan_retrieval("\ufdfa" * 50_000)
    assert plan.effective_mode.value == "local"


def test_honest_queries_unchanged():
    assert _normalize_query("Покажи ОБЩИЕ темы") == "покажи общие темы"
    assert _normalize_query("café résumé") == "café résumé"
    assert _normalize_query("ＷＨＹ connect") == "why connect"  # fullwidth folds


def test_invisible_split_cue_still_glued():
    # Mongolian FVS (format Mn) inside a cue word drops, gluing it.
    assert _normalize_query("th\u180bemes") == "themes"
    # Mc virama drops the same way.
    assert _normalize_query("th\ua9c0emes") == "themes"
    # Variation selector drops.
    assert _normalize_query("th\ufe0femes") == "themes"
    # Enclosing mark (Me) drops.
    assert _normalize_query("th\u20ddemes") == "themes"
    # Private-use (Co) and unassigned (Cn) drop.
    assert _normalize_query("th\ue000emes") == "themes"
    assert _normalize_query("th\u0378emes") == "themes"


def test_cf_between_words_stays_separator_not_glue():
    # ZWJ is Cf and not a blank glyph: becomes a space.
    assert _normalize_query("why\u200dconnect") == "why connect"


def test_zwsp_cf_becomes_separator_and_blank_glyph_drops():
    # ZWSP is Cf (not in the blank set): separator, the safe side.
    assert _normalize_query("th\u200bemes") == "th emes"
    # U+2800 braille blank is a blank glyph: dropped, gluing the cue.
    assert _normalize_query("th\u2800emes") == "themes"


def test_visible_combining_accent_kept():
    assert _normalize_query("cafe\u0301") == "café"
