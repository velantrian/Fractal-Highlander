"""Stressed / homoglyph negators and markers must reach the cue check.

The sequence tokeniser was [a-zäöüßа-яё]+: a stress mark inside a
negator, mention marker or restriction head split it ("ni\\u0301cht"
-> n/cht, "сло\\u0301вом" -> сло/вом, "phráse" -> phr/se, "ónly" ->
nly), a Cyrillic/Greek/small-capital twin made it a different token
("nоt", "nοt", "nᴏt"), and the cue then routed GLOBAL — discarding
local memory, the costly direction (probe 2026-12-16). Tokens are now
Unicode letters with mark continuation, folded for cue matching only:
acute/grave stress drops, letter-forming diacritics (ä/ö/ü, й, ё)
stay, exotic look-alikes fold centrally, and a mixed Latin/Cyrillic
token folds its minority look-alikes to the majority script.
"""
import pytest

from core.graphrag_policy import RetrievalMode, plan_retrieval

LOCAL = RetrievalMode.LOCAL
GLOBAL = RetrievalMode.GLOBAL
DRIFT = RetrievalMode.DRIFT


@pytest.mark.parametrize("query", [
    # Stressed negators (precomposed and combining spellings).
    "ni\u0301cht globale Themen",
    "kéine globalen Themen",
    "no\u0301t overall themes",
    "не\u0301 общие темы",
    "общие темы не\u0301 нужны",
    # Homoglyph / look-alike negators.
    "n\u043et overall themes",   # Cyrillic о
    "n\u043e overall themes",    # tie: folds to known "no"
    "n\u03bft overall themes",   # Greek omicron
    "n\u1d0ft overall themes",   # small-capital O
    # Stressed mention markers and restriction heads.
    "запись со сло\u0301вом почему",
    "the phra\u0301se overall themes",
    "o\u0301nly this note, overall themes",
    # Honest letter-forming diacritics still negate.
    "Hauptthemen sind nicht nötig",
])
def test_negated_or_mentioned_cue_stays_local(query):
    assert plan_retrieval(query).effective_mode is LOCAL


@pytest.mark.parametrize("query,mode", [
    ("о\u0301бщие темы", GLOBAL),          # stressed cue still cues
    ("в це\u0301лом покажи", GLOBAL),      # stressed phrase word
    ("gesamtüberblick", GLOBAL),           # ü is letter-forming
    ("общий обзор", GLOBAL),               # й is letter-forming
    ("th\u0435mes", GLOBAL),               # Cyrillic е twin of themes
    ("\u043e\u0431\u0449\u0438e", GLOBAL),  # Latin e twin of общие
    ("cafe\u0301 overall themes", GLOBAL),  # honest accent, real cue
    ("не знаю, покажи общие темы", GLOBAL),  # clause boundary holds
    ("not only overall themes", GLOBAL),   # inclusion, not negation
    ("не то\u0301лько общие темы", GLOBAL),
    ("wh\u0301y does this connect", DRIFT),
    ("свя\u0301зь между записями", DRIFT),  # stressed drift stem
    ("show however wholesale disconnected", LOCAL),  # substrings no cue
])
def test_honest_cues_and_controls(query, mode):
    assert plan_retrieval(query).effective_mode is mode
