"""agent_v6 stems must see non-Latin/Cyrillic words (probe 2026-12-16).

_stems used [a-zа-я0-9]: CJK/Greek/Hebrew/Arabic/Ukrainian words
vanished (search 0 hits; an unverified CJK/Greek clause padded onto
a CONFIRMED answer was invisible to the coverage check), café split
to caf and résumé to sum (colliding with the English word), Київ
was lost.  Unicode tokens + NFC + wide-char grams fix it at root.
"""

from __future__ import annotations

from core.agent_v6 import CorpusRecord, HostToolbox, _stems
from core.contracts_v6 import AtomicClaim, SearchIndexInput, SubmitVerdictInput
from core.verifier import Source


def test_diacritic_words_not_split_or_colliding():
    assert _stems("café résumé") == {"café", "résumé"}
    assert "sum" not in _stems("résumé")
    assert _stems("cafe\u0301") == _stems("café")  # decomposed == precomposed
    assert _stems("İstanbul") == {"istanb"}
    assert _stems("б\u0301ез") == {"без"}


def test_other_scripts_visible():
    assert _stems("Київ Україна") == {"київ", "україн"}
    assert _stems("αλφα βήτα") == {"αλφα", "βήτα"}
    assert _stems("שלום עולם") == {"שלום", "עולם"}
    assert _stems("กินข้าว") == {"กินข้า"}
    assert _stems("straße über") == {"strass", "über"}


def test_cjk_unigram_and_bigram_grams():
    stems = _stems("猫が好きです")
    assert {"猫", "好", "好き", "猫が"} <= stems
    assert _stems("猫") & stems and _stems("好き") & stems


def test_invisible_joiner_vs_separator():
    assert _stems("bud\u200bget") == {"budget"}
    assert _stems("hello\u2028world") == {"hello", "world"}


def test_legacy_stems_unchanged():
    assert _stems("бюджет города 2026") == {"бюджет", "города", "2026"}
    assert _stems("budget approved") == {"budget", "approv"}


def _tb(text):
    return HostToolbox([CorpusRecord(Source("DOC", text), "DOC")])


def test_search_finds_cjk_and_ukrainian_records():
    tb = _tb("猫が好きです。Київ — столиця.")
    assert tb.search_index(SearchIndexInput("猫")).hits
    assert tb.search_index(SearchIndexInput("Київ")).hits
    assert tb.search_index(SearchIndexInput("αλφα")).hits == ()


def test_confirmed_refused_with_unverified_cjk_padding():
    text = "Бюджет города утверждён советом."
    tb = _tb(text)
    sid = tb.search_index(SearchIndexInput("бюджет")).hits[0].src_id
    claim = AtomicClaim(text, "SOURCE", (f"{sid}:S1",))
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", text + " 猫が好きです αλφαβήτα", (claim,)))
    assert not out.accepted
    honest = tb.submit_verdict(SubmitVerdictInput("CONFIRMED", text, (claim,)))
    assert honest.accepted
