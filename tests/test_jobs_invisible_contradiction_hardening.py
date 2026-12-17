"""Invisible owner twins, contradictory finish verdicts, terminal flips.

Probed 2026-12-15: a braille-blank suffix minted an invisible owner
partition, completeness="complete" was attested beside failed_chunks,
unreadable warnings were dropped to a clean "done", and a published
terminal verdict could be rewritten done -> error -> pending.
"""
import pytest

from api import jobs

BLANKS = ["\u2800", "\u3164", "\ufffc", "\u115f", "\u1160"]


@pytest.fixture(autouse=True)
def _clean():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


@pytest.mark.parametrize("blank", BLANKS)
def test_invisible_owner_twin_refused(blank):
    assert jobs.create_upload_job("velan" + blank) == ""
    assert jobs.create_upload_job(blank) == ""
    jid = jobs.create_upload_job("velan")
    assert jobs.get_upload_job(jid, owner_id="velan" + blank) is None
    assert jobs.get_upload_job(jid, owner_id="velan") is not None


def test_invisible_profile_and_error_refused():
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", profile={"time\u2800": 1})
    assert not jobs.update_upload_job(
        jid, owner_id="velan", error="\u2800\u3164")
    assert jobs.update_upload_job(
        jid, owner_id="velan", profile={"total_time": 1},
        error="ValueError")


@pytest.mark.parametrize("result", [
    {"completeness": "complete", "chunks": 10, "failed_chunks": 5},
    {"completeness": "complete", "degraded_chunks": 1},
    {"completeness": "complete", "unconfirmed_writes": 1},
    {"completeness": "complete", "failed_chunks": "5"},
    {"completeness": "complete", "chunks": 2, "added": 999},
])
def test_complete_contradicted_by_counters_downgraded(result):
    jid = jobs.create_upload_job("velan")
    assert jobs.finish_upload_job(jid, result, owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done_with_warnings"
    assert job["completeness"] == "partial"
    assert "counters_contradict_complete" in job["warnings"]


@pytest.mark.parametrize("warnings", [
    [123] * 5, ["x"] * 10001, ["\u2800"], "oops",
])
def test_unreadable_warnings_never_clean_done(warnings):
    jid = jobs.create_upload_job("velan")
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "warnings": warnings},
        owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done_with_warnings"
    assert "warnings_unreadable" in job["warnings"]


def test_status_error_contradicts_complete():
    jid = jobs.create_upload_job("velan")
    assert jobs.finish_upload_job(
        jid, {"status": "error", "completeness": "complete"},
        owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "error" and job["completeness"] == "failed"


def test_terminal_verdict_is_final():
    jid = jobs.create_upload_job("velan")
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "chunks": 1, "added": 1,
         "skipped_existing": 0}, owner_id="velan")
    assert not jobs.finish_upload_job(
        jid, {"completeness": "failed"}, owner_id="velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", stage="pending")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done" and job["completeness"] == "complete"


def test_processed_cannot_exceed_total():
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", total_chunks=1, processed_chunks=999)
    assert jobs.update_upload_job(
        jid, owner_id="velan", total_chunks=2, processed_chunks=1)
    assert not jobs.update_upload_job(
        jid, owner_id="velan", processed_chunks=3)


def test_honest_pipeline_still_done():
    jid = jobs.create_upload_job("velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="ingest",
        total_chunks=2, processed_chunks=1)
    assert jobs.finish_upload_job(jid, {
        "status": "ok", "completeness": "complete", "chunks": 2,
        "added": 1, "skipped_existing": 1, "failed_chunks": 0,
        "warnings": []}, owner_id="velan", profile={"total_time": 0.5})
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done" and job["processed_chunks"] == 2
