"""Negation scope is clause-bound, not a flat 3-token window.

A negator 4-6 tokens before a cue in the same clause ("не нужно мне
сейчас общих тем", "do not show me the overall themes") still routed
GLOBAL and discarded local memory, as did post-cue refusal ("общие
темы не нужны", "overall themes are not needed"). The flat window
also bled across a comma: "не знаю, покажи общие темы" stayed LOCAL
although the negation belonged to the previous clause.
"""
import pytest

from core.graphrag_policy import RetrievalMode, plan_retrieval


@pytest.mark.parametrize("query", [
    # distant negator, same clause
    "не нужно мне сейчас общих тем, только эта запись",
    "не надо мне сейчас показывать общие темы, только эта запись",
    "не нужно мне сейчас вообще показывать общие темы",
    "do not show me the overall themes, just this note",
    "please do not give me any overall themes here",
    "zeige mir bitte keine Hauptthemen insgesamt, nur diese Notiz",
    # post-cue refusal
    "общие темы не нужны, только эта запись",
    "в целом не нужно, только эта запись",
    "overall themes are not needed, just this note",
    "global themes not wanted here, just this entry",
    "Hauptthemen sind nicht nötig, nur diese Notiz",
])
def test_distant_or_post_cue_negation_stays_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL


@pytest.mark.parametrize("query", [
    # negator belongs to the previous clause; the cue clause is honest
    "не знаю, покажи общие темы",
    "not sure, show overall themes",
    "ich weiß nicht, zeig mir die Hauptthemen",
    "не эта запись, а в целом какие темы",
    # honest cues keep routing
    "покажи общие темы",
    "show overall themes",
    "не только общие темы, но и эта запись",
    "not only overall themes but also this note",
    # post-cue words that are not refusal keep the cue
    "overall themes are not only local, show them",
    "общие темы не только про Аду, покажи их",
])
def test_clause_boundary_and_honest_cues_route_global(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.GLOBAL
