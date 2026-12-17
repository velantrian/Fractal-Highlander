"""Central boundary tokens for graphrag + exotic subjects in literal.

graphrag_policy kept its own mark-token regex because the central
word_tokens could not express its sequence: include_digits=False plus
clause punctuation interleaved as boundary tokens (negation scope
ends at a comma).  text_utils now takes opt-in boundary_chars, the
local regex is deleted, and routing must not regress on the
negator/mark/homoglyph cases of the previous cycle.

The literal answer_verifier dropped Hindi/Bengali/CJK subjects
entirely ([a-zäöüßа-яё] tokeniser): "भाषा has 100 users" confirmed
on "Beta has 100 users", a swapped 北京/上海 subject confirmed too,
while a pure exotic claim abstained even on verbatim evidence
(probe 2026-12-16: 8 bypasses, 4 fail-closed).  Exotic words now
anchor whole and every exotic word in the answer sentence must be
stated in the evidence sentence carrying the number.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.graphrag_policy import RetrievalMode, plan_retrieval
from core.text_utils import word_token_spans, word_tokens

LOCAL = RetrievalMode.LOCAL
GLOBAL = RetrievalMode.GLOBAL
DRIFT = RetrievalMode.DRIFT
BOUNDARY = ",.;:!?…"


def test_word_tokens_boundary_chars_interleaved_no_digits():
    assert word_tokens(
        "не знаю, покажи 123 темы; भाषा! 北京?",
        include_digits=False, boundary_chars=BOUNDARY,
    ) == ["не", "знаю", ",", "покажи", "темы", ";", "भाषा", "!",
          "北京", "?"]


def test_word_tokens_default_unchanged_no_boundary():
    # Backward compatibility: opt-in only, default drops punctuation
    # and keeps digits exactly as before.
    assert word_tokens("a,b; café 123") == ["a", "b", "café", "123"]
    assert word_tokens("a,b", include_digits=False) == ["a", "b"]


def test_word_token_spans_boundary_positions():
    assert word_token_spans(
        "не знаю, покажи", include_digits=False,
        boundary_chars=BOUNDARY,
    ) == [("не", 0, 2), ("знаю", 3, 7), (",", 7, 8),
          ("покажи", 9, 15)]


def test_word_tokens_boundary_mark_word_stays_whole():
    # A stressed negator beside a boundary is one token, not n/cht.
    assert word_tokens(
        "ni\u0301cht, globale Themen", include_digits=False,
        boundary_chars=BOUNDARY,
    ) == ["ni\u0301cht", ",", "globale", "Themen"]


@pytest.mark.parametrize("query,mode", [
    # Clause boundary ends negation scope; same-clause negator holds.
    ("не знаю, покажи общие темы", GLOBAL),
    ("не нужно общие темы", LOCAL),
    ("overall, but only this note", LOCAL),
    ("общие темы не нужны", LOCAL),
    ("overall themes are not needed", LOCAL),
    ("don't give overall themes", LOCAL),
    # Previous cycle: stressed / homoglyph negators and markers.
    ("ni\u0301cht globale Themen", LOCAL),
    ("kéine globalen Themen", LOCAL),
    ("n\u043et overall themes", LOCAL),   # Cyrillic о
    ("n\u03bft overall themes", LOCAL),   # Greek omicron
    ("n\u1d0ft overall themes", LOCAL),   # small-capital O
    ("запись со сло\u0301вом почему", LOCAL),
    ("the phra\u0301se overall themes", LOCAL),
    # Honest cues, phrases, quoted mention, digits ignored.
    ("в целом", GLOBAL),
    ("main themes", GLOBAL),
    ("не только общие темы", GLOBAL),
    ("not only overall themes", GLOBAL),
    ("«общие темы» найди запись", LOCAL),
    ("12345 общие 678 темы", GLOBAL),
    ("темы 123 общие; почему? как!", GLOBAL),
    ("भाषा विषय, общие темы", GLOBAL),
    ("বাংলা, не общие темы", LOCAL),
    ("北京 主题. общие темы", GLOBAL),
    ("wh\u0301y does this connect", DRIFT),
])
def test_graphrag_routing_parity_after_central_migration(query, mode):
    assert plan_retrieval(query).effective_mode is mode


@pytest.mark.parametrize("claim,evidence", [
    # Mixed exotic subject + Latin context, evidence drops/swaps it.
    ("भाषा has 100 users", "Beta has 100 users"),
    ("বাংলা has 100 users", "Beta has 100 users"),
    ("北京 has 100 users", "Beta has 100 users"),
    ("Alpha भाषा has 100 users", "Alpha has 100 users"),
    ("Alpha বাংলা has 100 users", "Alpha has 100 users"),
    ("Alpha 北京 has 100 users", "Alpha has 100 users"),
    ("भाषा has 100 users", "বাংলা has 100 users"),
    ("北京 has 100 users", "上海 has 100 users"),
    # Pure exotic claim, wrong/absent subject in evidence.
    ("भाषा समूह में 100 लोग हैं", "Beta has 100 users"),
    ("北京 有 100 人", "上海 有 100 人"),
    ("বাংলা দলে 100 জন", "ঢাকা দলে 100 জন"),
])
def test_exotic_subject_not_dropped_by_literal_layer(claim, evidence):
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(claim, evidence)


@pytest.mark.parametrize("claim,evidence", [
    ("भाषा has 100 users", "भाषा has 100 users"),
    ("北京 has 100 users", "北京 has 100 users"),
    # Pure exotic honest claims confirm now (were fail-closed).
    ("भाषा समूह में 100 लोग हैं", "भाषा समूह में 100 लोग हैं"),
    ("北京 有 100 人", "北京 有 100 人"),
    ("বাংলা দলে 100 জন", "বাংলা দলে 100 জন"),
    # Accent-fold parity: café keeps its established behaviour,
    # Київ anchors whole.
    ("Café has 100 users", "Cafe has 100 users"),
    ("Київ has 100 users", "Київ has 100 users"),
    ("Alpha has 100 users", "Alpha has 100 users"),
])
def test_exotic_subject_honest_claim_confirms(claim, evidence):
    status, _snippets, _correction = verify_against_evidence(
        claim, evidence)
    assert status is AnswerStatus.CONFIRMED
