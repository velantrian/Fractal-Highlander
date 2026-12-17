"""CONFIRMED must not attest a partial, truncated, padded or
conflict-shadowed answer (probe 2026-12-16).

submit_verdict parsed need_more/truncated and never read them, skipped
NOT_FOUND claims silently, never compared the user-facing answer with
the verified claims, and judged conflict relevance by a stem-overlap
heuristic a short claim could slip under. Each let a partial or
fabricated answer ride out under CONFIRMED.
"""

from __future__ import annotations

from core.agent_v6 import CorpusRecord, HostToolbox
from core.contracts_v6 import AtomicClaim, SearchIndexInput, SubmitVerdictInput
from core.verifier import Source

BUDGET = "Пилотный бюджет Gemini — не более $1."


def _tb(records=None):
    return HostToolbox(records or [CorpusRecord(Source("DOC", BUDGET), "DOC")])


def _src(tb, query="бюджет Gemini"):
    return tb.search_index(SearchIndexInput(query)).hits[0].src_id


def _good_claim(sid):
    return AtomicClaim(BUDGET, "SOURCE", (f"{sid}:S1",))


def test_confirmed_refused_when_truncated_or_need_more():
    tb = _tb()
    sid = _src(tb)
    for kw in ({"truncated": True}, {"need_more": True},
               {"truncated": True, "need_more": True,
                "expand_hint": "ещё не всё прочитано"}):
        out = tb.submit_verdict(SubmitVerdictInput(
            "CONFIRMED", BUDGET, (_good_claim(sid),), **kw))
        assert not out.accepted and out.final_verdict == "UNKNOWN", kw


def test_confirmed_refused_with_not_found_claim():
    tb = _tb()
    sid = _src(tb)
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", BUDGET,
        (_good_claim(sid),
         AtomicClaim("Адрес сервера не найден.", "NOT_FOUND", ()))))
    assert not out.accepted


def test_partial_with_not_found_still_honest():
    tb = _tb()
    sid = _src(tb)
    out = tb.submit_verdict(SubmitVerdictInput(
        "PARTIAL", BUDGET,
        (_good_claim(sid),
         AtomicClaim("Адрес сервера не найден.", "NOT_FOUND", ()))))
    assert out.accepted and out.final_verdict == "PARTIAL"


def test_confirmed_answer_must_be_covered_by_claims():
    tb = _tb()
    sid = _src(tb)
    padded = BUDGET + " Земля плоская, а луна из сыра."
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", padded, (_good_claim(sid),)))
    assert not out.accepted


def test_confirmed_answer_with_unclaimed_number_refused():
    tb = _tb()
    sid = _src(tb)
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", "Пилотный бюджет Gemini — не более $1, лимит 999.",
        (_good_claim(sid),)))
    assert not out.accepted


def test_confirmed_framing_words_still_allowed():
    tb = _tb()
    sid = _src(tb)
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", "Ответ: " + BUDGET, (_good_claim(sid),)))
    assert out.accepted and out.final_verdict == "CONFIRMED"


def test_confirmed_over_unresolved_conflict_refused_short_claim():
    records = [
        CorpusRecord(Source("A", "Бюджет проекта составляет десять евро.",
                            conflict_key="budget"), "A"),
        CorpusRecord(Source("B", "Бюджет проекта составляет двадцать евро.",
                            conflict_key="budget"), "B"),
    ]
    tb = _tb(records)
    hits = tb.search_index(SearchIndexInput("бюджет проекта", limit=10)).hits
    sid_a = next(h.src_id for h in hits if "десять" in h.snippet)
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", "Бюджет — десять евро.",
        (AtomicClaim("Бюджет — десять евро.", "SOURCE", (f"{sid_a}:S1",)),)))
    assert not out.accepted
    assert out.feedback.error_code == "ERR_CONFLICT_UNRESOLVED"
