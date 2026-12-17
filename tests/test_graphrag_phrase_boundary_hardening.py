"""Phrase cues must match whole adjacent words, never substrings.

A false GLOBAL is the costly direction: it discards local memory.
"в целомости", "xво всех" or "main themesx" contain a global phrase
as a substring but ask about one local thing. The drift stem
"connect" likewise caught Connecticut/connector/connective.
"""
import pytest

from core.graphrag_policy import RetrievalMode, plan_retrieval


@pytest.mark.parametrize("query", [
    "в целомости этого документа что сказано",
    "нав целом что в этой записи",
    "в целомx этой записи",
    "xво всех записях что",
    "во всехx записях что",
    "xпо всему архиву что",
    "по всемуx архиву что",
    "main themesx of this note",
    "целом в этой записи",
    "всех во записях что",
    "всему по архиву что",
    "в очень целом виде эта запись",
    "во всех-всех записях",  # adjacent phrase words are во/всех? see below
])
def test_embedded_phrase_substring_is_not_global(query):
    # The hyphenated repeat really does contain adjacent во+всех tokens,
    # so it is the one honest GLOBAL in this list.
    expected = (RetrievalMode.GLOBAL if query.startswith("во всех-")
                else RetrievalMode.LOCAL)
    assert plan_retrieval(query).effective_mode is expected


@pytest.mark.parametrize("query", [
    "Какие темы в целом?",
    "в  целом по проектам",
    "во\u00a0всех проектах что общего",
    "по всему архиву пройдись",
    "В ЦЕЛОМ что видно",
    "(во всех) проектах",
    "в-целом что видно",
    "main themes of the corpus",
])
def test_honest_phrase_still_global(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.GLOBAL


@pytest.mark.parametrize("query", [
    "connecticut trip notes",
    "connector cable for the laptop",
    "connective tissue in this note",
    "connectors list",
])
def test_connect_stem_false_friends_are_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL


@pytest.mark.parametrize("query", [
    "how do these connect",
    "why are they connected",
    "connection between the projects",
    "connections between notes",
    "connecting the two ideas",
    "connectivity of the graph",
])
def test_honest_connect_forms_still_drift(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.DRIFT
