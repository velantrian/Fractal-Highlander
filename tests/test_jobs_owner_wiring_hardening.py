"""Jobs owner wiring: no-owner must not bypass an owned job (2026-12-15).

Probes that failed before: /upload validated the owner but created the
job ownerless, /upload/status read it without an owner, background
ingest updated it without an owner, and api.jobs treated "no owner
presented" as allowed for every job -- so the owner check was opt-in
for any holder of a job id.
"""
from datetime import datetime, timezone

import pytest

import api.jobs as jobs


@pytest.fixture(autouse=True)
def _clean_jobs():
    with jobs._lock:
        jobs._upload_jobs.clear()
    yield
    with jobs._lock:
        jobs._upload_jobs.clear()


def test_no_owner_caller_cannot_touch_owned_job():
    jid = jobs.create_upload_job(owner_id="user-A")
    assert jobs.get_upload_job(jid) is None
    assert jobs.update_upload_job(jid, stage="done") is False
    assert jobs.set_job_timing(
        jid, "ingest_started_at", datetime.now(timezone.utc)) is False
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "chunks": 1}) is False
    assert jobs.delete_upload_job(jid) is False
    assert jid not in jobs.get_all_jobs()
    # The exact owner still can, and nothing above changed the job.
    job = jobs.get_upload_job(jid, owner_id="user-A")
    assert job["stage"] == "pending" and job["owner_status"] == "present"


def test_ownerless_job_stays_internal_only():
    jid = jobs.create_upload_job()
    assert jobs.get_upload_job(jid)["owner_status"] == "OWNER_MISSING"
    assert jobs.update_upload_job(jid, stage="ingest") is True
    assert set(jobs.get_all_jobs()) == {jid}
    # A presented owner never matches an ownerless job.
    assert jobs.get_upload_job(jid, owner_id="user-A") is None
    assert jobs.update_upload_job(jid, owner_id="user-A", stage="done") is False
    assert jobs.delete_upload_job(jid, owner_id="user-A") is False


def test_mid_job_owner_swap_cannot_hijack():
    jid = jobs.create_upload_job(owner_id="user-A")
    assert jobs.update_upload_job(
        jid, owner_id="user-A", stage="ingest", processed_chunks=1)
    # Identity changes mid-job: B (and no-owner) cannot read or alter it.
    assert jobs.get_upload_job(jid, owner_id="user-B") is None
    assert jobs.update_upload_job(
        jid, owner_id="user-B", stage="done") is False
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "chunks": 1},
        owner_id="user-B") is False
    job = jobs.get_upload_job(jid, owner_id="user-A")
    assert job["stage"] == "ingest" and job["processed_chunks"] == 1


def test_upload_creates_owned_job_and_status_is_owner_scoped(monkeypatch):
    from fastapi.testclient import TestClient

    import app as app_module

    monkeypatch.setenv("FRACTAL_API_TOKEN", "tok")

    async def fake_graphiti():
        return object()

    async def fake_revision(_graphiti):
        return 0, None

    spawned = []

    def fake_spawn(coro, name=None):
        spawned.append(name)
        coro.close()

    monkeypatch.setattr(app_module, "get_graphiti_dep", fake_graphiti)
    monkeypatch.setattr(app_module, "read_erasure_state", fake_revision)
    monkeypatch.setattr(app_module, "spawn", fake_spawn)

    client = TestClient(app_module.app, raise_server_exceptions=False)
    headers = {"Authorization": "Bearer tok"}
    resp = client.post(
        "/upload", headers=headers,
        files={"file": ("note.txt", b"hello invented world", "text/plain")},
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    owner = app_module._owner()
    job = jobs.get_upload_job(job_id, owner_id=owner)
    assert job is not None and job["owner_id"] == owner
    assert job["owner_status"] == "present"
    assert jobs.get_upload_job(job_id) is None  # no-owner bypass closed

    status = client.get(f"/upload/status/{job_id}", headers=headers)
    assert status.status_code == 200
    assert status.json()["owner_id"] == owner

    # A legacy ownerless job is not readable through the API any more:
    # the route presents the owner, who never matches OWNER_MISSING.
    legacy = jobs.create_upload_job()
    gone = client.get(f"/upload/status/{legacy}", headers=headers)
    assert gone.status_code == 404
    assert spawned and spawned[0].startswith("upload:")
