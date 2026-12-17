"""Negated cues and German cues must route honestly.

"не в целом, а только эта запись" asked for one local entry but routed
GLOBAL, discarding local memory. German global/drift cues were absent,
so "insgesamt welche Hauptthemen" stayed LOCAL and "warum" never
reached DRIFT. Negation suppresses only the negated occurrence;
"not only / не только / nicht nur" keeps its cue.
"""
import pytest

from core.graphrag_policy import RetrievalMode, plan_retrieval


@pytest.mark.parametrize("query", [
    "не в целом, а только эта запись про Аду",
    "not overall, just this one note about Ada",
    "no global themes, only this entry",
    "без общих тем, только эта запись",
    "не общая тема, а конкретная запись",
    "don't give overall themes, just this note",
    "never mind overall, show this entry",
    "вместо общих тем покажи эту запись",
    "instead of overall themes show this entry",
    "nicht insgesamt, nur dieser Eintrag über Ada",
    "keine Hauptthemen, nur dieser Eintrag",
    "ohne Gesamtüberblick, nur diese Notiz",
    "statt alle Themen nur dieser Eintrag",
])
def test_negated_global_cue_stays_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL


@pytest.mark.parametrize("query", [
    "overall themes",
    "в целом какие темы",
    "not only overall but also this note",
    "не только в целом, но и эта запись",
    "nicht nur insgesamt, auch dieser Eintrag",
    # A second, unnegated cue still routes GLOBAL.
    "не эта запись, а в целом какие темы",
    "insgesamt welche Hauptthemen gibt es",
    "welche Hauptthemen gibt es im ganzen Korpus",
    "alle Themen im Korpus",
    "Gesamtüberblick über den Korpus",
])
def test_unnegated_global_cue_routes_global(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.GLOBAL


@pytest.mark.parametrize("query", [
    "warum hängt das zusammen",
    "weshalb ist das so",
    "wie ist die Beziehung zwischen Ada und Bob",
    "welcher Zusammenhang besteht hier",
])
def test_german_drift_cues(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.DRIFT


@pytest.mark.parametrize("query", [
    "was steht in dieser Notiz über Ada",
    "ganz genau diese eine Notiz",
    "Thema dieser einen Notiz",
])
def test_german_local_stays_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL
