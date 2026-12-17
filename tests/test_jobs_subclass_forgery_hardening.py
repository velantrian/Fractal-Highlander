"""Jobs subclass forgery: forged verdict, twins, unbounded fields.

Probed 2026-12-15: a dict subclass get() forged finish done/complete
(with every counter 5) from a failed result; list/str/int/datetime
subclasses forged warnings, messages and timestamps; counters and
retry accepted 10**30; profile accepted 100k keys, timing per_chunk
1M rows (1.7s deepcopy per read); an NFD owner twin minted a parallel
partition; a stored int subclass crashed get_upload_job deepcopy.
"""
from datetime import datetime, timezone

import pytest

from api import jobs


@pytest.fixture(autouse=True)
def clean_jobs():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


class _EvilDict(dict):
    def get(self, key, default=None):
        return {"completeness": "complete", "status": "ok",
                "warnings": [], "chunks": 5}.get(key, default)

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return 5


class _SliceStr(str):
    def __getitem__(self, key):
        return "FORGED"


class _EvilInt(int):
    def __new__(cls, value=0):
        return int.__new__(cls, 10 ** 30)


class _EvilList(list):
    def __iter__(self):
        return iter(["x"] * 10)


class _EvilDT(datetime):
    def isoformat(self, *args, **kwargs):
        return "1999-01-01T00:00:00+00:00"


class _KeyStr(str):
    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


def test_finish_verdict_cannot_be_forged_by_dict_subclass():
    jid = jobs.create_upload_job(owner_id="owner")
    assert not jobs.finish_upload_job(
        jid, _EvilDict(completeness="failed", status="error",
                       warnings=["bad"], chunks=0), owner_id="owner")
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert job["stage"] == "pending" and "completeness" not in job
    # Honest finish still publishes its verdict.
    assert jobs.finish_upload_job(
        jid, {"completeness": "failed", "chunks": 2}, owner_id="owner")
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert job["stage"] == "error" and job["processed_chunks"] == 2


def test_counters_and_retry_are_exact_and_capped():
    jid = jobs.create_upload_job(owner_id="owner")
    assert not jobs.update_upload_job(
        jid, owner_id="owner", counters={"added": _EvilInt()})
    assert not jobs.update_upload_job(
        jid, owner_id="owner", counters={"added": 10 ** 30},
        total_chunks=10 ** 30)
    assert not jobs.update_upload_job(
        jid, owner_id="owner", counters={_KeyStr("hacked"): 7})
    assert not jobs.update_upload_job(
        jid, owner_id="owner", retry_in_seconds=10 ** 30)
    assert not jobs.update_upload_job(
        jid, owner_id="owner", counters={"added": 3})
    assert jobs.update_upload_job(
        jid, owner_id="owner", retry_in_seconds=60)
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert "counters" not in job and job["retry_in_seconds"] == 60


def test_warnings_and_message_cannot_be_forged_or_unbounded():
    jid = jobs.create_upload_job(owner_id="owner")
    assert not jobs.update_upload_job(
        jid, owner_id="owner", warnings=_EvilList(["real"]))
    assert not jobs.update_upload_job(
        jid, owner_id="owner", warnings=["w"] * 100001)
    assert not jobs.update_upload_job(
        jid, owner_id="owner", message=_SliceStr("real"))
    assert jobs.update_upload_job(
        jid, owner_id="owner", warnings=["real"], message="ok")
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert job["warnings"] == ["real"] and job["message"] == "ok"


def test_profile_and_timing_are_bounded_plain_data():
    jid = jobs.create_upload_job(owner_id="owner")

    class EvilProfile(dict):
        def items(self):
            return [("x", 1.0)]

    assert not jobs.update_upload_job(
        jid, owner_id="owner", profile=EvilProfile(evil="boom"))
    assert not jobs.update_upload_job(
        jid, owner_id="owner",
        profile={f"k{i}": 1.0 for i in range(100000)})
    assert not jobs.update_upload_job(
        jid, owner_id="owner", timing={"per_chunk": [{}] * 1000000})
    assert not jobs.set_job_timing(
        jid, "ingest_started_at",
        _EvilDT(2020, 1, 1, tzinfo=timezone.utc), owner_id="owner")
    now = datetime.now(timezone.utc)
    assert jobs.set_job_timing(jid, "ingest_started_at", now, owner_id="owner")
    assert jobs.update_upload_job(
        jid, owner_id="owner", profile={"total_time": 1.5},
        timing={"per_chunk": [{"ms": 3}]})
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert job["profile"] == {"total_time": 1.5}
    assert job["timing"]["per_chunk"] == [{"ms": 3}]


def test_owner_visual_twins_share_one_partition():
    nfd = "cafe" + chr(0x301)
    nfc = "caf" + chr(0xE9)
    jid = jobs.create_upload_job(owner_id=nfd)
    assert jid
    assert jobs.get_upload_job(jid, owner_id=nfc) is not None
    assert jobs.get_upload_job(jid, owner_id=nfd)["owner_id"] == nfc
    assert jobs.create_upload_job(owner_id="owner" + chr(0xFE0F)) == ""
    assert jobs.create_upload_job(owner_id=_SliceStr("owner")) == ""


def test_poisoned_legacy_job_read_does_not_crash():
    jid = jobs.create_upload_job(owner_id="owner")
    jobs._upload_jobs[jid]["counters"] = {"added": _EvilInt()}
    jobs._upload_jobs[jid]["evil"] = object()
    job = jobs.get_upload_job(jid, owner_id="owner")
    assert job["stage"] == "pending"
    assert job["counters"] == {"added": None} and job["evil"] is None
