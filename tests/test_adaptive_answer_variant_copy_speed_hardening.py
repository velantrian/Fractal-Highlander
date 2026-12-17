"""Huge-query routing must stay fast without losing a single variant.

_routing_variants built twelve 100k copies (four bases x two homoglyph
translations) and dedup then threw most away: a plain Russian paste
kept 2 variants but paid ~90ms of identical translations plus a
second spelled-out collapse of an unchanged fold, so classify() took
~150ms against the 0.2s huge-query bound and failed under parallel
load (2026-12-16). Equal bases now share one pair of copies, a base
with no source letter is not translated at all, and an unchanged
look-alike fold reuses the collapsed copy. The emitted variant tuple
is byte-identical to the old construction (oracle-checked); these
tests pin the routing decisions that depend on each variant family
and the speed margin.
"""
import time

import pytest

from core.adaptive_answer import Route, _routing_variants, classify


@pytest.mark.parametrize("query", [
    "dеlete file",          # Cyrillic е inside Latin verb
    "oплати счёт",          # Latin o inside Russian verb
    "у д а л и файл",       # spelled-out verb
    "d e l e t e",          # spelled-out English verb
    "passwοrd",             # Greek omicron secret
    "dᴇlete",               # small-capital look-alike
    "ѕend money",           # Cyrillic dze look-alike
    "delete_file",          # underscore-hidden verb
])
def test_each_variant_family_still_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST, query


@pytest.mark.parametrize("query", [
    "не удаляй файл",
    "pay attention",
    "Что такое код?",
    "А. С. Пушкин",
])
def test_honest_queries_stay_fast(query):
    assert classify(query).route is Route.FAST, query


def test_plain_paste_variants_are_deduped_not_duplicated():
    # Plain Russian: cleaned == collapsed == folded, so only the base
    # and its Cyrillic->Latin copy survive; no Latin source letter
    # means no Latin->Cyrillic copy is minted.
    variants = _routing_variants("слово " * 100)
    assert len(variants) == 2
    assert len(set(variants)) == 2


def test_huge_query_classification_has_speed_margin():
    query = "слово " * 20000  # 120k chars, past the 100k scan ceiling
    started = time.perf_counter()
    decision = classify(query)
    elapsed = time.perf_counter() - started
    # Old construction: ~0.15s, flaky against the 0.2s bound in
    # test_adaptive_answer under parallel load. Now ~0.06s; assert
    # with headroom so the margin itself is regression-tested.
    assert elapsed < 0.12, elapsed
    assert decision.route is Route.DEEP_FIRST
    assert "unscanned_long_query" in decision.reasons
    assert classify(query + " удали файл").route is Route.DEEP_FIRST
