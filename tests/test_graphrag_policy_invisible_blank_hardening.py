"""Invisible/blank glyphs must not evade or forge GraphRAG routing.

Probed 2026-12-15 ~19:05 CET: a braille-blank/combining/private-use-only
query was attested with a LOCAL plan, "th<U+2800>emes" and fullwidth
"ｔｈｅｍｅｓ" evaded the GLOBAL cue, and a blank-only plan reason passed.
"""
import pytest

from core.graphrag_policy import RetrievalMode, RetrievalPlan, plan_retrieval


@pytest.mark.parametrize(
    "query",
    [
        "\u2800",  # braille blank
        "\u3164",  # Hangul filler blank
        "\ufffc",  # object replacement
        "\ue000",  # private use (Co)
        "\u0378",  # unassigned (Cn)
        "\u0301",  # combining only
        "---???",  # punctuation only: no visible base
        "\u2800\ue000\u0301",
    ],
)
def test_invisible_or_baseless_query_rejected(query):
    with pytest.raises(ValueError, match="query is empty"):
        plan_retrieval(query)
    with pytest.raises(ValueError, match="query is empty"):
        plan_retrieval(query, "local")


@pytest.mark.parametrize(
    "query",
    [
        "th\u2800emes",  # braille blank inside cue
        "th\ue000emes",  # private use inside cue
        "th\u0378emes",  # unassigned inside cue
        "th\ufffcemes",  # object replacement inside cue
        "th\ufe0femes",  # variation selector inside cue
        "те\u2800мы",  # Cyrillic cue split by blank
        "\uff54\uff48\uff45\uff4d\uff45\uff53",  # fullwidth themes
        "main\u00a0themes",  # NBSP phrase twin
    ],
)
def test_invisible_or_fullwidth_cue_still_routes_global(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.GLOBAL


def test_invisible_inside_drift_cue_still_routes_drift():
    assert plan_retrieval("wh\u2800y").effective_mode is RetrievalMode.DRIFT


def test_cf_separator_does_not_join_words():
    # ZWJ between whole words is a separator, not glue: "why" cue survives.
    assert plan_retrieval("why\u200dconnect").effective_mode is RetrievalMode.DRIFT


@pytest.mark.parametrize("reason", ["\u2800", "ok\u2800", "ok\u3164", "---"])
def test_blank_or_baseless_reason_rejected(reason):
    with pytest.raises(ValueError, match="reason"):
        RetrievalPlan(
            RetrievalMode.LOCAL, RetrievalMode.LOCAL,
            True, True, True, False, 0.0, 1.0, reason,
        )


def test_honest_queries_still_route():
    assert plan_retrieval("What did Alice say?").effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("Какие темы в целом?").effective_mode is RetrievalMode.GLOBAL
    assert plan_retrieval("Почему это связано?").effective_mode is RetrievalMode.DRIFT
    assert plan_retrieval("🙂").effective_mode is RetrievalMode.LOCAL
