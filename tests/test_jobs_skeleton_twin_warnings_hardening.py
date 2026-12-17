"""Jobs skeleton twins + strict update warnings (2026-12-16 probe).

Owner "l1" beside "I1" (also O0/00, ace/all-Cyrillic асе, e1/е1,
Ox/Ох) minted parallel job partitions nobody can tell apart;
profile/per_chunk dicts accepted twin keys; update-path warnings
silently dropped non-text entries. Matching stays exact: a twin
requester is denied, never folded into the honest partition.
"""
import pytest

from api import jobs


@pytest.fixture(autouse=True)
def _clean():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


@pytest.mark.parametrize("first,second", [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("Velan", "velan"),
])
def test_twin_owner_partition_refused(first, second):
    assert jobs.create_upload_job(owner_id=first)
    assert jobs.create_upload_job(owner_id=second) == ""


def test_singleton_twin_shaped_owner_and_same_owner_ok():
    assert jobs.create_upload_job(owner_id="l1")
    assert jobs.create_upload_job(owner_id="l1")


@pytest.mark.parametrize("first,second", [("s5", "55"), ("z2", "22"),
                                          ("rn", "m"), ("cl", "d")])
def test_distinct_lookalikes_stay_distinct(first, second):
    assert jobs.create_upload_job(owner_id=first)
    assert jobs.create_upload_job(owner_id=second)


def test_twin_requester_still_denied_exact():
    jid = jobs.create_upload_job(owner_id="l1")
    assert jobs.get_upload_job(jid, owner_id="I1") is None
    assert jobs.get_upload_job(jid, owner_id="l1") is not None


def test_profile_twin_keys_refused_atomically():
    jid = jobs.create_upload_job(owner_id="velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", profile={"l1": 1, "I1": 2})
    assert jobs.get_upload_job(jid, owner_id="velan")["profile"][
        "chunking_time"] == 0


def test_per_chunk_twin_keys_refused():
    jid = jobs.create_upload_job(owner_id="velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan",
        timing={"per_chunk": [{"ace": 1, "асе": 2}]})


def test_profile_distinct_keys_ok():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", profile={"s5": 1, "55": 2})


@pytest.mark.parametrize("bad", [123, None, {"x": 1}, ["nested"], True])
def test_update_warnings_non_text_refused(bad):
    jid = jobs.create_upload_job(owner_id="velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", warnings=[bad, "real warning"])
    assert jobs.get_upload_job(jid, owner_id="velan")["warnings"] == []


def test_update_warnings_all_text_ok():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", warnings=["real warning"])
    assert jobs.get_upload_job(jid, owner_id="velan")["warnings"] == [
        "real warning"]


def test_finish_warnings_unreadable_still_named_not_dropped():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "chunks": 1, "added": 1,
              "skipped_existing": 0, "warnings": [123, "real"]},
        owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done_with_warnings"
    assert "warnings_unreadable" in job["warnings"]
    assert "real" in job["warnings"]
