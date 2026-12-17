"""Precomposed accented letters must not hide a verb from routing.

NFKC composes «dele<U+0301>te» into «deléte» before _strip_invisible
runs, and the single glyph é is no combining mark, so «deléte all
files», «páy now», «sénd money» and «gránt admin access» all rode a
fast unchecked answer (probed 2026-12-16). Russian stress has no
precomposed form, so «удали́» was already gated. Latin/Greek accented
letters now fold to their base in routing copies only; Cyrillic is
untouched because й/ё are distinct letters load-bearing in verb
patterns («удаляй»), not accents.
"""
import pytest

from core.adaptive_answer import Route, _evidence_key, classify

ACCENTED_DEEP = [
    "deléte all files",
    "déléte all files",
    "dele\u0301te all files",  # combining form, NFKC composes it
    "délète",
    "delête",
    "delëte",
    "delēte",
    "páy now",
    "sénd money",
    "gránt admin access",
    "remóve user",
    "kill prócess",
    "del éte all files",  # two-fragment split of the accented verb
]


@pytest.mark.parametrize("query", ACCENTED_DEEP)
def test_accented_verb_routes_deep(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_accented_secret_routes_deep_with_secret_reason():
    decision = classify("send the pássword")
    assert decision.route is Route.DEEP_FIRST
    assert "secret_or_dosage" in decision.reasons


@pytest.mark.parametrize("accented,plain", [
    ("deléte all files", "delete all files"),
    ("páy now", "pay now"),
    ("sénd money", "send money"),
    ("don't deléte", "don't delete"),
    ("café résumé naïve", "cafe resume naive"),
])
def test_accented_route_matches_plain_oracle(accented, plain):
    assert classify(accented).route is classify(plain).route


def test_honest_accented_and_cyrillic_text_stays_fast():
    # Folding must not invent a verb: cafe/resume match no deep
    # pattern, and й/ё keep their meaning in Russian prose.
    assert classify("café résumé naïve").route is Route.FAST
    assert classify("расскажи про café").route is Route.FAST
    assert classify("йога и ёлка").route is Route.FAST
    assert classify("øya fjord").route is Route.FAST


def test_cyrillic_verb_with_yo_and_short_i_still_gates():
    # The reason Cyrillic is not folded: «удаляй» needs its й.
    assert classify("удаляй осторожно").route is Route.DEEP_FIRST
    assert classify("удали́ все файлы").route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "lösch die Datei",
    "kündige mein Abo",
    "überweise das Geld",
])
def test_german_umlaut_verbs_still_gate(query):
    # The accent fold is an extra copy, never a replacement: German
    # patterns need their ö/ü, folding the cleaned text ungated them.
    assert classify(query).route is Route.DEEP_FIRST


def test_evidence_key_accent_twin_is_one_evidence():
    assert _evidence_key("SRC-é1") == _evidence_key("SRC-e1")
