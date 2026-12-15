"""CN/CO/CP/CQ/CR hardening: claim identity, dedupe review, memory ops."""
import asyncio

import pytest

from core.dedupe_review import entity_candidate_report, episode_candidate_report
from core.ingest_atomicity import (
    acquire_ingest_claim,
    claim_key,
    classify_episode_origin,
    finalize_episode_identity,
    mark_ingest_claim_failed,
)
from core.memory_ops import MemoryOps, _score, clear_recent_memories


class _FakeDriver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append(kwargs)

        class _Result:
            records = [{"token": "t", "uuid": "e", "attempts": 1}]

        return _Result()


class _FakeGraphiti:
    def __init__(self):
        self.driver = _FakeDriver()


def test_claim_key_separator_collision_is_rejected():
    # ("a:b", "c") and ("a", "b:c") used to be the same claim.
    with pytest.raises(ValueError):
        claim_key("a:b", "c")
    with pytest.raises(ValueError):
        claim_key("a", "b:c")
    assert claim_key("knowledge", "abc123") == "knowledge:abc123"


@pytest.mark.parametrize("group,fingerprint", [
    (12, "f"), ("g", ["f"]), (" g", "f"), ("g\n", "f"), ("", "f"), ("g", "  "),
    (True, "f"), (None, "f"),
])
def test_claim_key_rejects_non_string_or_dirty_parts(group, fingerprint):
    with pytest.raises(ValueError):
        claim_key(group, fingerprint)


@pytest.mark.parametrize("ttl", [float("inf"), float("nan"), True, "300", 2.5, 10**18])
def test_acquire_claim_rejects_bad_ttl_before_driver(ttl):
    graphiti = _FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(acquire_ingest_claim(
            graphiti, group_id="g", fingerprint="f", ttl_seconds=ttl))
    assert graphiti.driver.calls == []


def test_classify_and_finalize_reject_junk_identity():
    graphiti = _FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(classify_episode_origin(
            graphiti, episode_uuid=123, origin_class="owner"))
    with pytest.raises(ValueError):
        asyncio.run(classify_episode_origin(
            graphiti, episode_uuid="e", origin_class="owner",
            authoritative_fact="yes"))
    with pytest.raises(ValueError):
        asyncio.run(classify_episode_origin(
            graphiti, episode_uuid="e", origin_class=["owner"]))
    with pytest.raises(ValueError):
        asyncio.run(finalize_episode_identity(
            graphiti, episode_uuid="", group_id="g", fingerprint="f",
            claim_token="t", user_id=["x"], origin_class="owner"))
    with pytest.raises(ValueError):
        asyncio.run(finalize_episode_identity(
            graphiti, episode_uuid="e", group_id="g", fingerprint="f",
            claim_token="t", user_id=None, origin_class="owner",
            ingest_quality="unknown", content_sha256="GARBAGE\nnothex"))
    with pytest.raises(ValueError):
        asyncio.run(mark_ingest_claim_failed(
            graphiti, group_id="g", fingerprint="f", token="t", error_type=123))
    assert graphiti.driver.calls == []


def test_dedupe_same_uuid_is_not_a_self_duplicate():
    report = episode_candidate_report([
        {"uuid": "u1", "group_id": "g", "text": "ключ у Ани"},
        {"uuid": "u1", "group_id": "g", "text": "ключ у Ани"},
    ])
    assert report["candidate_groups"] == []
    report = entity_candidate_report([
        {"uuid": "u", "group_id": "g", "normalized_name": "n"},
        {"uuid": "u", "group_id": "g", "normalized_name": "n"},
    ])
    assert report["candidate_groups"] == []


def test_dedupe_never_coerces_identity_types():
    # 12 and "12" are different identities; True is not 1.
    report = episode_candidate_report([
        {"uuid": 12, "group_id": "g", "text": "hi"},
        {"uuid": "12", "group_id": "g", "text": "hi"},
        {"uuid": True, "group_id": "g", "text": "hi"},
    ])
    assert report["candidate_groups"] == []
    assert len(report["excluded"]) == 2


def test_dedupe_malformed_rows_excluded_not_crashing():
    report = episode_candidate_report([
        "junk", None, 5,
        {"uuid": "a", "group_id": 1, "text": "hi"},
        {"uuid": "b", "group_id": "g", "text": [1, 2]},
        {"uuid": "c", "group_id": "g", "text": "hi"},
        {"uuid": "d", "group_id": "g", "text": "hi"},
    ])
    assert report["candidate_groups"][0]["uuids"] == ["c", "d"]
    assert len(report["excluded"]) == 5
    with pytest.raises(TypeError):
        episode_candidate_report("abc")
    with pytest.raises(TypeError):
        entity_candidate_report({"uuid": "x"})


def test_score_nan_inf_bool_fall_back_to_default():
    assert _score([float("nan")], 0, 0.5) == 0.5
    assert _score([float("inf")], 0, 0.5) == 0.5
    assert _score([True], 0, 0.5) == 0.5
    assert _score(["junk"], 0, 0.5) == 0.5
    assert _score([0.9], 0, 0.5) == 0.9


def test_memory_ops_rejects_junk_identity_and_scopes():
    with pytest.raises(ValueError):
        MemoryOps(object(), ["x"])
    with pytest.raises(ValueError):
        MemoryOps(object(), "  ")
    ops = MemoryOps(object(), "u")
    with pytest.raises(ValueError):
        ops._resolve_scopes("personal")  # not namespaces p/e/r/s...
    with pytest.raises(ValueError):
        ops._resolve_scopes([123, None, True, "  "])
    assert ops._resolve_scopes([" personal ", "personal"]) == [
        ops._resolve_scopes(["personal"])[0]]
    assert clear_recent_memories(["x"]) == 0


def test_remember_text_rejects_non_string_inputs():
    ops = MemoryOps(object(), "u")
    with pytest.raises(ValueError):
        asyncio.run(ops.remember_text(123))
    with pytest.raises(ValueError):
        asyncio.run(ops.remember_text("hi", memory_type=["x"]))
    with pytest.raises(ValueError):
        asyncio.run(ops.search_memory("q", include_episodes="false"))
    with pytest.raises(ValueError):
        asyncio.run(ops.search_memory("q", as_of="2026-01-01"))
