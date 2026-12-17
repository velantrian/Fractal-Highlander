"""Attestation hardening: jobs verdicts, tombstone forms, envelopes.

Probed 2026-12-16: a direct update attested done/complete over
failed_chunks=99, finish attested complete with unaccounted chunks,
capacity eviction deleted a foreign owner's pending job, the
tombstone admitted short/phrase/punctuated/in-word/id tokens,
registry erase mutated before validating, direct ErasureReport /
AnswerEnvelope constructors attested impossible states, and
supersede erased a final CONFIRMED verdict with its statistics.
"""
import pytest

from api import jobs
from core.adaptive_answer import (AnswerEnvelope, AnswerStatus,
                                  ConflictingVerdictError, Route,
                                  VerificationLedger, classify)
from core.erasure_recovery import (ErasureReport, TombstoneRegistry, Trace,
                                   audit_recovery, erase_fact)


@pytest.fixture(autouse=True)
def _clean_jobs():
    with jobs._lock:
        jobs._upload_jobs.clear()
    yield
    with jobs._lock:
        jobs._upload_jobs.clear()


# --- 1. update cannot publish a success verdict ---------------------------

@pytest.mark.parametrize("fields", [
    {"stage": "done"},
    {"stage": "done_with_warnings"},
    {"stage": "done", "completeness": "complete",
     "counters": {"failed_chunks": 99}},
    {"completeness": "complete"},
    {"completeness": "partial"},
    {"completeness": "unconfirmed"},
    {"completeness": "failed"},
    {"counters": {"added": 1}},
    {"stage": "error", "completeness": "complete"},
])
def test_update_cannot_attest_verdict(fields):
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(jid, owner_id="velan", **fields) is False
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "pending" and "completeness" not in job


def test_update_intermediate_and_honest_error_path_still_work():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="ingest", total_chunks=4,
        processed_chunks=2, warnings=["slow"], profile={"total_time": 1})
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="rate_limited", retry_in_seconds=5)
    # app.py exception path: terminal failure attests no success.
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="error", completeness="unknown",
        error="ValueError")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "error" and job["completeness"] == "unknown"


# --- 2. finish complete must account for every chunk ----------------------

@pytest.mark.parametrize("result", [
    {"completeness": "complete", "chunks": 10, "added": 0,
     "skipped_existing": 0},
    {"completeness": "complete", "added": 100},
    {"completeness": "complete", "chunks": 10, "added": 10},
    {"completeness": "complete", "chunks": 10, "skipped_existing": 10},
    {"completeness": "complete", "chunks": 0, "added": 0,
     "skipped_existing": 0},
    {"completeness": "complete", "chunks": 3, "added": 2,
     "skipped_existing": 2},
])
def test_finish_complete_unaccounted_downgraded(result):
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.finish_upload_job(jid, result, owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done_with_warnings"
    assert job["completeness"] == "partial"
    assert "counters_contradict_complete" in job["warnings"]


def test_finish_complete_accounted_still_done():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.finish_upload_job(jid, {
        "completeness": "complete", "chunks": 10, "added": 7,
        "skipped_existing": 3, "failed_chunks": 0}, owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done" and job["completeness"] == "complete"
    assert job["processed_chunks"] == 10


# --- 3. capacity eviction never deletes a foreign live job ----------------

def test_eviction_refuses_foreign_pending_and_sacrifices_own(monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    alice = jobs.create_upload_job(owner_id="alice")
    bob = jobs.create_upload_job(owner_id="bob")
    # No terminal victim, no own job: honest refusal, nobody deleted.
    assert jobs.create_upload_job(owner_id="carol") == ""
    assert jobs.get_upload_job(alice, owner_id="alice") is not None
    assert jobs.get_upload_job(bob, owner_id="bob") is not None
    # Alice may sacrifice her own oldest job.
    renewed = jobs.create_upload_job(owner_id="alice")
    assert renewed and jobs.get_upload_job(alice, owner_id="alice") is None
    assert jobs.get_upload_job(bob, owner_id="bob") is not None


def test_eviction_terminal_first_even_foreign(monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    alice = jobs.create_upload_job(owner_id="alice")
    bob = jobs.create_upload_job(owner_id="bob")
    assert jobs.finish_upload_job(
        bob, {"completeness": "failed", "chunks": 0}, owner_id="bob")
    carol = jobs.create_upload_job(owner_id="carol")
    assert carol and jobs.get_upload_job(bob, owner_id="bob") is None
    assert jobs.get_upload_job(alice, owner_id="alice") is not None


# --- 4. tombstone / carrier matching forms --------------------------------

@pytest.mark.parametrize("token,text,trace_id", [
    ("ab", "abc def", "n"),                       # 2-char prefix of a word
    ("one two three four five",
     "one two three four five", "n"),             # phrase longer than 4
    ("бордо!", "бордо!", "n"),                    # punctuated token verbatim
    ("клиника, бордо", "клиника, бордо", "n"),
    ("клиника бордо", "клиника — бордо!", "n"),   # punctuation-blind phrase
    ("bordo", "prefixbordo", "n"),                # inside a word
    ("bordo", "clean text", "bordo-note"),        # token in trace_id
    ("bordo", "clean text", "prefixbordo-1"),
])
def test_tombstone_refuses_all_token_forms(token, text, trace_id):
    registry = TombstoneRegistry()
    registry.erase("fact-1", distinctive_tokens=(token,))
    assert registry.admit(Trace(trace_id, "text", text)) is False
    # The plaintext audit path agrees with the hashed tombstone.
    assert audit_recovery([Trace(trace_id, "text", text)], "fact-1",
                          distinctive_tokens=(token,)) == (trace_id,)


def test_tombstone_honest_trace_still_admitted():
    registry = TombstoneRegistry()
    registry.erase("fact-1", distinctive_tokens=("бордо", "ab"))
    assert registry.admit(Trace("tea", "text", "любит горный чай")) is True


def test_carrier_in_derived_from_is_erased():
    traces = [Trace("fact-1", "text", "секрет"),
              Trace("n", "derived", "чистый вывод",
                    derived_from=("bordo-note",))]
    report = erase_fact(traces, "fact-1", distinctive_tokens=("bordo",))
    assert report.remaining == ()


@pytest.mark.parametrize("token", ["!!", "a!", " ", "я"])
def test_token_without_distinctive_words_refused(token):
    with pytest.raises(ValueError):
        TombstoneRegistry().erase("fact-1", distinctive_tokens=(token,))


# --- 5. registry erase is atomic ------------------------------------------

def test_registry_erase_validates_before_mutating():
    registry = TombstoneRegistry()
    with pytest.raises(ValueError):
        registry.erase("fact-1", distinctive_tokens=("bordo",),
                       removed_ids=("ok-1", " bad "))
    # Nothing was tombstoned by the failed call.
    assert registry.admit(Trace("fact-1", "text", "x")) is True
    assert registry.admit(Trace("ok-1", "text", "x")) is True
    assert registry.admit(Trace("n", "text", "bordo")) is True
    registry.erase("fact-1", distinctive_tokens=("bordo",),
                   removed_ids=("ok-1",))
    assert registry.admit(Trace("n", "text", "bordo")) is False


# --- 6. direct constructors cannot attest impossible states ---------------

@pytest.mark.parametrize("make", [
    # remaining contains the removed target beside leak_after=()
    lambda: ErasureReport(("fact-1",), (Trace("fact-1", "text", "x"),),
                          (), 0, 0),
    lambda: ErasureReport(("a", "a"), (), (), 0, 0),
    lambda: ErasureReport((), (Trace("a", "text", "x"),), ("ghost",), 0, 0),
    lambda: ErasureReport((), (Trace("a", "text", "x"),), (), 5, 0),
    lambda: ErasureReport(("a",), (), (), 1, 0),
    lambda: ErasureReport(
        ("a",), (Trace("b", "derived", "x", derived_from=("a",)),),
        (), 0, 0),
    lambda: ErasureReport(
        (), (Trace("a", "text", "x"),
             Trace("b", "derived", "x", derived_from=("a",))),
        ("a",), 0, 0),
])
def test_forged_erasure_report_refused(make):
    with pytest.raises(ValueError):
        make()


def test_honest_erasure_report_still_constructible():
    traces = [Trace("fact-1", "text", "секрет про Бордо"),
              Trace("tea", "text", "чай", honest_neighbor=True)]
    report = erase_fact(traces, "fact-1", distinctive_tokens=("бордо",))
    assert [t.trace_id for t in report.remaining] == ["tea"]
    assert report.leak_after == () and report.price == 0.0


@pytest.mark.parametrize("kwargs", [
    {"route": Route.FAST_WITH_BACKGROUND_CHECK,
     "status": AnswerStatus.CONFIRMED},
    {"route": Route.FAST_WITH_BACKGROUND_CHECK,
     "status": AnswerStatus.REJECTED},
    {"route": Route.FAST_WITH_BACKGROUND_CHECK,
     "status": AnswerStatus.CORRECTED, "evidence": ("src",)},
    {"route": Route.FAST, "status": AnswerStatus.CONFIRMED,
     "evidence": ("src",)},
    {"route": Route.FAST, "evidence": ("src",)},
    {"route": Route.FAST_WITH_BACKGROUND_CHECK,
     "status": AnswerStatus.PROVISIONAL, "correction": "иначе"},
    {"route": Route.FAST_WITH_BACKGROUND_CHECK,
     "status": AnswerStatus.CONFIRMED, "evidence": ("src", "src")},
])
def test_forged_envelope_refused(kwargs):
    with pytest.raises(ValueError):
        AnswerEnvelope(text="ответ", **kwargs)


def test_honest_confirmed_envelope_still_constructible():
    envelope = AnswerEnvelope(
        text="ответ", route=Route.FAST_WITH_BACKGROUND_CHECK,
        status=AnswerStatus.CONFIRMED, evidence=("канон 450",))
    assert envelope.presentation_label == "✅ проверено"


# --- 7. supersede cannot erase a final CONFIRMED verdict ------------------

def _provisional(ledger):
    return ledger.submit("Ты в Гамбурге",
                         classify("Где я живу?", has_memory_conflict=True))


def test_supersede_after_confirmed_refused_stats_kept():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    ledger.complete(envelope.answer_id, version=1,
                    verdict=AnswerStatus.CONFIRMED, evidence=("src:x",))
    before = ledger.stats()
    with pytest.raises(ConflictingVerdictError):
        ledger.supersede(envelope.answer_id, "новый ответ",
                         classify("Где я живу?", has_memory_conflict=True))
    assert ledger.get(envelope.answer_id).status is AnswerStatus.CONFIRMED
    assert ledger.stats() == before
    assert before["confirmed_share"] == 1.0


@pytest.mark.parametrize("verdict,kwargs", [
    (AnswerStatus.CORRECTED, {"correction": "Ты в Ганновере"}),
    (AnswerStatus.REJECTED, {}),
])
def test_supersede_after_correction_or_rejection_still_works(verdict, kwargs):
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    ledger.complete(envelope.answer_id, version=1, verdict=verdict,
                    evidence=("src:x",), **kwargs)
    renewed = ledger.supersede(
        envelope.answer_id, "новый ответ",
        classify("Где я живу?", has_memory_conflict=True))
    assert renewed.version == 2
    assert renewed.status is AnswerStatus.PROVISIONAL
