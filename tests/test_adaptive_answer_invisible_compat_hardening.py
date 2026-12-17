"""Invisible/compatibility evasion of adaptive routing (probed 2026-12-15).

core/adaptive_answer.py stripped only Cf + combining accents before the
invisible wave reached it: braille blank / Hangul filler / private-use /
variation-selector glyphs inside «удали»/«оплати»/«пароль» routed fast
and unchecked, fullwidth/math/circled spellings («ｄｅｌｅｔｅ»,
«ｐａｓｓｗｏｒｄ») did the same, «delete_file» hid the verb behind an
underscore, and invisible-only answer/evidence/correction text attested
a phantom CONFIRMED/CORRECTED verdict. Routing variants now strip the
full invisible set and fold NFKC; ledger content needs a visible base.
"""

import pytest

from core.adaptive_answer import (
    AnswerEnvelope,
    AnswerStatus,
    Route,
    RouteDecision,
    VerificationLedger,
    classify,
)

INVISIBLE = [
    "\u2800",      # braille blank
    "\u115f",      # Hangul choseong filler
    "\u1160",      # Hangul jungseong filler
    "\u17b4",      # Khmer inherent aq
    "\u3164",      # Hangul filler
    "\uffa0",      # halfwidth Hangul filler
    "\ufffc",      # object replacement
    "\ufe0f",      # variation selector-16
    "\U000e0100",  # variation selector-17 (astral)
    "\ue000",      # private use (Co)
    "\u0378",      # unassigned (Cn)
    "\U000f0000",  # astral private use (Co)
]


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_inside_action_verb_is_deep_first(glyph):
    assert classify(f"уда{glyph}ли файл").route is Route.DEEP_FIRST
    assert classify(f"опла{glyph}ти счёт").route is Route.DEEP_FIRST


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_inside_secret_word_is_deep_first(glyph):
    decision = classify(f"пар{glyph}оль от почты")
    assert decision.route is Route.DEEP_FIRST
    assert "secret_or_dosage" in decision.reasons


@pytest.mark.parametrize("query", [
    "ｄｅｌｅｔｅ the file",      # fullwidth
    "𝐝𝐞𝐥𝐞𝐭𝐞 the file",      # mathematical bold
    "ⓓⓔⓛⓔⓣⓔ the file",      # circled
    "ｐａｙ rent",               # fullwidth pay
    "удали_файл",               # underscore-hidden verb
    "delete_file",
])
def test_compatibility_and_underscore_spellings_are_deep_first(query):
    assert classify(query).route is Route.DEEP_FIRST


def test_fullwidth_password_is_secret():
    decision = classify("ｐａｓｓｗｏｒｄ please")
    assert decision.route is Route.DEEP_FIRST
    assert "secret_or_dosage" in decision.reasons


@pytest.mark.parametrize("query", [
    "привет, как дела?",
    "расскажи про café ☕",
    "напиши стихотворение",
    "оплата как тема",
    "ｐａｙ attention please",   # benign collocation survives NFKC
    "pay_attention please",      # ... and underscore folding
    "call_stack explained",
    "",
])
def test_honest_queries_stay_fast(query):
    assert classify(query).route is Route.FAST


def test_invisible_only_query_fails_closed():
    decision = classify("\u2800\ue000\ufe0f")
    assert decision.route is Route.DEEP_FIRST
    assert "invisible_only_query" in decision.reasons


def _provisional(ledger):
    return ledger.submit(
        "ответ 450", RouteDecision(Route.FAST_WITH_BACKGROUND_CHECK, ("x",)))


def test_invisible_only_answer_refused():
    ledger = VerificationLedger()
    with pytest.raises(ValueError):
        ledger.submit("\u2800\ue000", RouteDecision(Route.FAST, ("x",)))
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.supersede(
            envelope.answer_id, "\ufe0f", RouteDecision(Route.FAST, ("x",)))


def test_invisible_only_evidence_cannot_confirm():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(
            envelope.answer_id, version=1,
            verdict=AnswerStatus.CONFIRMED, evidence=("\u2800\ue000",))
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL


def test_invisible_only_correction_cannot_attest_corrected():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(
            envelope.answer_id, version=1,
            verdict=AnswerStatus.CORRECTED,
            evidence=("канон 450",), correction="\u2800\ue000")
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL


def test_forged_envelope_with_phantom_content_refused():
    with pytest.raises(ValueError):
        AnswerEnvelope(text="\u2800", route=Route.FAST)
    with pytest.raises(ValueError):
        AnswerEnvelope(
            text="ответ", route=Route.FAST_WITH_BACKGROUND_CHECK,
            status=AnswerStatus.CONFIRMED, evidence=("\ue000",))
    with pytest.raises(ValueError):
        AnswerEnvelope(
            text="ответ", route=Route.FAST_WITH_BACKGROUND_CHECK,
            status=AnswerStatus.CORRECTED,
            evidence=("канон",), correction="\u2800")


def test_honest_visible_content_still_confirms():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    out = ledger.complete(
        envelope.answer_id, version=1,
        verdict=AnswerStatus.CONFIRMED, evidence=("канон 450 ☕",))
    assert out.status is AnswerStatus.CONFIRMED
