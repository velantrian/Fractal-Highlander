"""Adoption / contradiction hardening for core.persist_outcomes.

Probed 2026-12-15: an ownerless pending entry could be adopted by the
first named user recording a terminal verdict over it; a pending entry
could carry a forged episode/error; "persisted" could carry an error;
chunk counters without their total attested an unbounded partition;
arbitrary strings ("../../etc") became registry keys.
"""
import pytest

from core import persist_outcomes as p


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


def test_ownerless_pending_cannot_be_adopted():
    p.mark_pending("chat:1", user_id=None)
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": "ep1"},
                        user_id="mallory")
    assert p.get("chat:1", user_id="mallory") is None
    # The internal ownerless flow itself still works.
    assert p.record("chat:1", {"status": "persisted", "episode_uuid": "ep1"})
    assert p.get("chat:1")["status"] == "persisted"
    assert p.get("chat:1", user_id="mallory") is None


def test_ownerless_terminal_repeat_by_named_user_refused():
    assert p.record("chat:2", {"status": "failed", "error": "x"})
    assert not p.record("chat:2", {"status": "failed", "error": "x"},
                        user_id="mallory")


def test_pending_must_be_bare():
    for outcome in (
        {"status": "pending", "episode_uuid": "forged"},
        {"status": "pending", "error": "boom"},
        {"status": "pending", "chunks": {"chunks": 1, "added": 1}},
    ):
        assert not p.record("chat:3", outcome, user_id="u1")
    p.mark_pending("chat:3", user_id="u1")
    entry = p.get("chat:3", user_id="u1")
    assert entry["status"] == "pending" and entry["episode_uuid"] is None


def test_persisted_with_error_refused_partial_keeps_error():
    assert not p.record("chat:4", {"status": "persisted", "error": "disk full"},
                        user_id="u1")
    assert p.record("chat:4", {"status": "partial", "episode_uuid": "ep9",
                               "error": "disk full"}, user_id="u1")


def test_chunk_counters_require_total():
    assert not p.record("doc:1", {"status": "partial", "chunks": {
        "added": 10**12, "failed_chunks": 10**12}}, user_id="u1")
    assert p.record("doc:1", {"status": "partial", "chunks": {
        "chunks": 3, "added": 2, "failed_chunks": 1}}, user_id="u1")


def test_persist_id_shape():
    for bad in ("../../etc", "a/b", "a\\b", "nocolon", ":suffix", "kind:",
                "a:b:c", ""):
        assert not p.record(bad, {"status": "persisted"}, user_id="u1")
        assert p.get(bad, user_id="u1") is None
    pid = p.new_persist_id("chat")
    p.mark_pending(pid, user_id="u1")
    assert p.record(pid, {"status": "persisted", "episode_uuid": "ep1"},
                    user_id="u1")
    assert p.get(pid, user_id="u1")["status"] == "persisted"


def test_honest_owned_flow_unchanged():
    p.mark_pending("chat:9", user_id="owner")
    assert p.record("chat:9", {"status": "persisted", "episode_uuid": "ep1"},
                    user_id="owner")
    assert p.record("chat:9", {"status": "persisted", "episode_uuid": "ep1"},
                    user_id="owner")  # identical repeat idempotent
    assert p.get("chat:9", user_id="other") is None
