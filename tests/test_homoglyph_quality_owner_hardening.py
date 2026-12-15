"""Homoglyph identifiers, quality_score scale, jobs owner (2026-12-15).

Search refused a mixed Cyrillic/Latin group_id while ingest minted it;
quality_score had no documented scale and coerced strings; upload jobs
had no owner at all, so any holder of an id could read/update/delete.
"""
import pytest

from core.text_utils import is_mixed_script_identifier
from knowledge.ingest import _clean_label
from experience.models import ExperienceIngestRequest
import api.jobs as jobs

CYR_A = "\u0430"  # Cyrillic small a, looks like Latin a


def test_mixed_script_detector():
    assert is_mixed_script_identifier(CYR_A + "dmin")
    assert is_mixed_script_identifier("group-" + CYR_A)
    assert not is_mixed_script_identifier("admin")
    assert not is_mixed_script_identifier("\u0433\u0440\u0443\u043f\u043f\u0430")  # pure Cyrillic
    assert not is_mixed_script_identifier("group-1")


def test_ingest_identifiers_reject_homoglyphs_but_labels_may_be_bilingual():
    for field in ("group_id", "user_id", "episode_uuid", "job_id"):
        with pytest.raises(ValueError):
            _clean_label(CYR_A + "dmin", field)
    assert _clean_label("admin", "group_id") == "admin"
    # Free human labels keep bilingual text.
    assert _clean_label("\u041f\u0440\u043e\u0435\u043a\u0442 Velantrim", "source_description")
    assert _clean_label("\u0412\u0435\u043b\u0430\u043d Velan", "person_name")


def test_quality_score_scale_is_zero_to_one_without_coercion():
    assert ExperienceIngestRequest(quality_score=0).quality_score == 0.0
    assert ExperienceIngestRequest(quality_score=1).quality_score == 1.0
    assert ExperienceIngestRequest(quality_score=0.5).quality_score == 0.5
    for bad in (-0.001, 1.001, 100, -100, "0.5", True, float("nan"), float("inf")):
        with pytest.raises(Exception):
            ExperienceIngestRequest(quality_score=bad)


def test_jobs_owner_missing_is_explicit_never_invented():
    jobs._upload_jobs.clear()
    jid = jobs.create_upload_job()
    job = jobs.get_upload_job(jid)
    assert job["owner_id"] is None
    assert job["owner_status"] == "OWNER_MISSING"
    # A presented owner does not match an ownerless job.
    assert jobs.get_upload_job(jid, owner_id="user-A") is None


def test_jobs_owner_isolation_and_dirty_owner():
    jobs._upload_jobs.clear()
    assert jobs.create_upload_job(owner_id="") == ""
    assert jobs.create_upload_job(owner_id=CYR_A + "dmin") == ""
    assert jobs.create_upload_job(owner_id=123) == ""
    jid = jobs.create_upload_job(owner_id="user-A")
    assert jid
    assert jobs.get_upload_job(jid, owner_id="user-A")["owner_status"] == "present"
    # Other owner: indistinguishable from missing, nothing changes.
    assert jobs.get_upload_job(jid, owner_id="user-B") is None
    assert jobs.update_upload_job(jid, owner_id="user-B", stage="done") is False
    assert jobs.delete_upload_job(jid, owner_id="user-B") is False
    assert jobs.get_upload_job(jid, owner_id="user-A")["stage"] == "pending"
    assert set(jobs.get_all_jobs(owner_id="user-B")) == set()
    assert set(jobs.get_all_jobs(owner_id="user-A")) == {jid}
    # Owner cannot be forged through update fields.
    assert jobs.update_upload_job(jid, owner_id="user-A", owner_id_forge="x") is False
    assert jobs.delete_upload_job(jid, owner_id="user-A") is True
