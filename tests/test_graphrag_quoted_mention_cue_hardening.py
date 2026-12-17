"""Quoted/mentioned cues are mentions, not routing requests.

"он написал «общие темы» — найди эту запись" asks for one local entry,
but the quoted cue routed GLOBAL and discarded local memory. Same for
meta mentions ("со словом почему", "the phrase overall themes").
Erring LOCAL keeps evidence; an explicit mode still overrides.
German allgemeine/globale Themen and "big picture" were the opposite
gap: honest global requests that stayed LOCAL.
"""
import pytest

from core.graphrag_policy import RetrievalMode, plan_retrieval


@pytest.mark.parametrize("query", [
    "он написал «общие темы» — найди эту запись",
    "she wrote 'overall themes' — find that note",
    'she wrote "overall themes" — find that note',
    "er schrieb „allgemeine Themen“ — finde diese Notiz",
    "покажи запись со словом почему",
    "find the note containing the word why",
    "что означает фраза общие темы?",
    "what does the phrase overall themes mean?",
    "overall, but only this note",
    "общие темы, но только эта запись",
])
def test_mentioned_or_restricted_cue_stays_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL


@pytest.mark.parametrize("query", [
    "покажи общие темы",
    "show overall themes",
    "allgemeine Themen zeigen",
    "globale Themen zeigen",
    "Gesamtbild zeigen",
    "show the big picture",
    # Honest cue beside a quoted mention still routes.
    "он написал «привет» — покажи общие темы",
    "не только общие темы, но и эта запись",
])
def test_honest_global_cue_still_routes(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.GLOBAL


def test_explicit_mode_overrides_mention():
    plan = plan_retrieval("он написал «общие темы»", "global")
    assert plan.effective_mode is RetrievalMode.GLOBAL
