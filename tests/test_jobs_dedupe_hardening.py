"""Jobs/dedupe hardening: forged stage, dirty types, visual twins, noise."""
from datetime import datetime, timedelta, timezone

import pytest

from api import jobs
from core.dedupe_review import entity_candidate_report, episode_candidate_report
from queries.dedupe import duplicate_groups, purge_deleted


@pytest.fixture(autouse=True)
def clean_jobs():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


def test_get_job_returns_copy_not_live_reference():
    jid = jobs.create_upload_job()
    leaked = jobs.get_upload_job(jid)
    leaked["stage"] = "done"
    leaked["profile"]["total_time"] = 999
    leaked["warnings"].append("forged")
    fresh = jobs.get_upload_job(jid)
    assert fresh["stage"] == "pending"
    assert fresh["profile"]["total_time"] == 0
    assert fresh["warnings"] == []
    all_jobs = jobs.get_all_jobs()
    all_jobs[jid]["stage"] = "done"
    assert jobs.get_upload_job(jid)["stage"] == "pending"


def test_update_whitelist_atomic_and_dirty_ids():
    jid = jobs.create_upload_job()
    assert jobs.update_upload_job(jid, stage="ingest", processed_chunks=2)
    assert not jobs.update_upload_job(jid, stage="done", evil=1)
    assert jobs.get_upload_job(jid)["stage"] == "ingest"  # no partial update
    assert not jobs.update_upload_job(jid, stage="hacked")
    assert not jobs.update_upload_job(jid, processed_chunks=True)
    assert not jobs.update_upload_job(jid, processed_chunks=-1)
    assert not jobs.update_upload_job(jid, started_at="2999-01-01")
    assert not jobs.update_upload_job(["x"], stage="done")
    assert jobs.get_upload_job({"a": 1}) is None
    assert not jobs.delete_upload_job(None)


def test_finish_verdict_cannot_be_overridden_or_crash():
    jid = jobs.create_upload_job()
    assert not jobs.finish_upload_job(jid, "complete")
    assert jobs.finish_upload_job(
        jid, {"completeness": "failed", "warnings": "oops", "chunks": True},
        stage="done", completeness="complete")
    job = jobs.get_upload_job(jid)
    assert job["stage"] == "error"
    assert job["completeness"] == "failed"
    assert job["warnings"] == []
    assert job["processed_chunks"] == 0  # bool chunks not a counter
    jid2 = jobs.create_upload_job()
    assert jobs.finish_upload_job(jid2, {"completeness": "complete", "chunks": 3,
                                  "added": 3, "skipped_existing": 0})
    assert jobs.get_upload_job(jid2)["stage"] == "done"
    assert jobs.get_upload_job(jid2)["processed_chunks"] == 3


def test_cleanup_dirty_age_and_timestamps():
    fresh = jobs.create_upload_job()
    old = jobs.create_upload_job()
    jobs._upload_jobs[old]["started_at"] = (
        datetime.now(timezone.utc) - timedelta(days=2)).replace(tzinfo=None).isoformat()
    dirty = jobs.create_upload_job()
    jobs._upload_jobs[dirty]["started_at"] = 12345
    for bad_age in (float("nan"), float("inf"), "24", True, 0, -1):
        assert jobs.cleanup_old_jobs(bad_age) == 0
    assert jobs.cleanup_old_jobs(24) == 1  # naive old job cleaned, dirty kept
    assert jobs.get_upload_job(fresh) is not None
    assert jobs.get_upload_job(dirty) is not None


def test_set_job_timing_whitelist():
    jid = jobs.create_upload_job()
    now = datetime.now(timezone.utc)
    assert jobs.set_job_timing(jid, "ingest_started_at", now)
    assert jobs.get_upload_job(jid)["timing"]["ingest_started_at"] == now
    assert not jobs.set_job_timing(jid, "started_at", now)
    assert not jobs.set_job_timing(jid, "ingest_started_at", "now")
    assert not jobs.set_job_timing("nope", "ingest_started_at", now)


def test_dedupe_review_visual_twins_and_unknown_case():
    report = entity_candidate_report([
        {"uuid": "1", "group_id": "g", "normalized_name": "anna"},
        {"uuid": "2", "group_id": "g", "normalized_name": "an\u200bna"},
        {"uuid": "3\u202e", "group_id": "g", "normalized_name": "anna"},
    ])
    assert len(report["candidate_groups"]) == 1
    assert report["candidate_groups"][0]["uuids"] == ["1", "2"]
    assert report["excluded"][0]["reason"] == "MISSING_ID_GROUP_OR_NAME"
    episodes = episode_candidate_report([
        {"uuid": "1", "group_id": "Unknown", "text": "hi"},
        {"uuid": "2", "group_id": "UNKNOWN", "text": "hi"},
    ])
    assert episodes["candidate_groups"] == []
    assert len(episodes["excluded"]) == 2


def test_duplicate_groups_noise_is_not_duplicates():
    rows = [
        {"uuid": "1", "group_id": "g", "text": "same"},
        {"uuid": "2", "group_id": "g", "text": "same"},
        {"uuid": "1", "group_id": "g", "text": "same"},      # self-listing
        {"uuid": "3", "group_id": "unknown", "text": "same"},
        {"uuid": "4", "group_id": "g", "text": "  "},
        {"uuid": "5", "group_id": "g", "text": ""},
        {"uuid": None, "group_id": "g", "text": "same"},
        {"uuid": "6", "group_id": "other", "text": "same"},  # other namespace
        "garbage",
    ]
    groups = duplicate_groups(rows)
    assert len(groups) == 1
    assert sorted(r["uuid"] for r in groups[0]) == ["1", "2"]
    assert duplicate_groups(None) == []
    assert duplicate_groups("rows") == []


@pytest.mark.asyncio
async def test_purge_deleted_rejects_dirty_days():
    for bad in (True, 0, -3, "7", 1.5, None):
        with pytest.raises(ValueError):
            await purge_deleted(driver=None, days=bad)
