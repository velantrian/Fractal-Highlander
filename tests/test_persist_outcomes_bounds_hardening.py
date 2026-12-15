"""Persist-outcome registry must stay a bounded verdict ledger, not a blob store.

Probed 2026-12-15: record() deep-copied any caller dict verbatim (5 MB blob,
extra api_key field, int episode_uuid, non-string keys all stored and echoed
by GET /persist/{id}), and a same-status terminal repeat silently rewrote
episode_uuid/error — the first final word stood only as a status word.
"""
import pytest

from core import persist_outcomes as p


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


def test_arbitrary_fields_and_blobs_refused():
    assert not p.record("chat:1", {"status": "persisted", "blob": "z" * 5_000_000}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted", "api_key": "x"}, user_id="u")
    assert not p.record("chat:1", {"status": "failed", 1: "x"}, user_id="u")
    assert p.get("chat:1", user_id="u") is None


def test_episode_and_error_must_be_bounded_inert_values():
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": 123}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": " a "}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": "a\nb"}, user_id="u")
    assert not p.record("chat:1", {"status": "failed", "error": {"x": "y"}}, user_id="u")
    assert not p.record("chat:1", {"status": "failed", "error": "e" * 1001}, user_id="u")
    assert p.record("chat:1", {"status": "failed", "episode_uuid": None, "error": "E"}, user_id="u")


def test_chunks_counters_whitelisted_non_negative_ints():
    ok = {"status": "partial", "episode_uuid": None, "error": None,
          "chunks": {"chunks": 3, "added": 2, "failed_chunks": 1}}
    assert p.record("document:1", ok, user_id="u")
    entry = p.get("document:1", user_id="u")
    assert entry["chunks"] == {"chunks": 3, "added": 2, "failed_chunks": 1}
    entry["chunks"]["added"] = 99  # returned copy must not mutate the ledger
    assert p.get("document:1", user_id="u")["chunks"]["added"] == 2
    for bad in ({"chunks": {"added": True}}, {"chunks": {"added": -1}},
                {"chunks": {"added": "2"}}, {"chunks": {"secret": 1}},
                {"chunks": [1, 2]}):
        assert not p.record("document:2", {"status": "partial", **bad}, user_id="u")


def test_terminal_repeat_cannot_rewrite_episode_or_error():
    assert p.record("chat:1", {"status": "persisted", "episode_uuid": "ep-a", "error": None}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": "ep-b", "error": None}, user_id="u")
    assert not p.record("chat:1", {"status": "persisted", "episode_uuid": "ep-a", "error": "x"}, user_id="u")
    # Identical repeat is idempotent and keeps the original verdict.
    assert p.record("chat:1", {"status": "persisted", "episode_uuid": "ep-a", "error": None}, user_id="u")
    entry = p.get("chat:1", user_id="u")
    assert entry["episode_uuid"] == "ep-a" and entry["error"] is None


def test_owner_must_be_a_real_id():
    assert not p.record("chat:1", {"status": "pending"}, user_id="  ")
    assert not p.record("chat:1", {"status": "pending"}, user_id="u" * 257)
    assert not p.record("chat:1", {"status": "pending"}, user_id=42)
    p.mark_pending("chat:1", user_id="u")
    assert p.get("chat:1", user_id="u")["status"] == "pending"
