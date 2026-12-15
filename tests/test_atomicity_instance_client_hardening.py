"""EL-EP hardening: claim identity, monotonic origin trust, instance id,
graphiti client env/embedder boundary, MemoryOps user/scope identity."""
import asyncio
import math

import pytest

from core import graphiti_client as gc
from core import instance
from core.ingest_atomicity import (
    acquire_ingest_claim,
    claim_key,
    classify_episode_origin,
    finalize_episode_identity,
    mark_ingest_claim_episode_created,
    mark_ingest_claim_failed,
)
from core.memory_ops import MemoryOps


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return _Res([{"uuid": "e1", "token": "t"}])


class _G:
    def __init__(self):
        self.driver = _Driver()


@pytest.mark.parametrize("group,fingerprint", [
    ("velan\u202e", "fp"), ("g", "fp\u200b"), ("g\x7f", "fp"),
    ("g\ud800", "fp"), ("g" * 513, "fp"), ("g", "f" * 513),
])
def test_claim_key_rejects_lookalike_and_oversized_parts(group, fingerprint):
    with pytest.raises(ValueError):
        claim_key(group, fingerprint)


@pytest.mark.parametrize("ttl", [0, -5, 29])
def test_acquire_claim_rejects_ttl_below_floor_before_driver(ttl):
    graphiti = _G()
    with pytest.raises(ValueError):
        asyncio.run(acquire_ingest_claim(
            graphiti, group_id="g", fingerprint="f", ttl_seconds=ttl))
    assert graphiti.driver.calls == []


def test_claim_ids_reject_newline_bidi_and_oversized_before_driver():
    graphiti = _G()
    for token, episode in [("t\nFORGED", "e1"), ("t", "e\u202e1"), ("t" * 513, "e1")]:
        with pytest.raises(ValueError):
            asyncio.run(mark_ingest_claim_episode_created(
                graphiti, group_id="g", fingerprint="f",
                token=token, episode_uuid=episode))
    with pytest.raises(ValueError):
        asyncio.run(finalize_episode_identity(
            graphiti, episode_uuid="e1", group_id="g", fingerprint="f",
            claim_token="t", user_id="velan\nadmin", origin_class="owner"))
    assert graphiti.driver.calls == []


def test_cleaned_token_is_the_one_sent_to_driver():
    graphiti = _G()
    asyncio.run(mark_ingest_claim_episode_created(
        graphiti, group_id="g", fingerprint="f",
        token="  t  ", episode_uuid=" e1 "))
    params = graphiti.driver.calls[-1][1]
    assert params["token"] == "t" and params["episode_uuid"] == "e1"


def test_mark_failed_error_type_is_inert():
    graphiti = _G()
    asyncio.run(mark_ingest_claim_failed(
        graphiti, group_id="g", fingerprint="f", token="t",
        error_type="E\u202evil\ud800\nnext"))
    stored = graphiti.driver.calls[-1][1]["error_type"]
    assert "\u202e" not in stored and "\n" not in stored
    assert all(not (0xD800 <= ord(ch) <= 0xDFFF) for ch in stored)


def test_classify_origin_cannot_upgrade_trust():
    graphiti = _G()
    asyncio.run(classify_episode_origin(
        graphiti, episode_uuid="e1", origin_class="owner",
        authoritative_fact=True))
    query, params = graphiti.driver.calls[-1]
    assert "e.origin_class IS NULL" in query
    assert "$origin_rank <=" in query
    assert "CASE e.origin_class" in query
    assert params["origin_rank"] == 3


def test_finalize_origin_cannot_upgrade_preclassified_episode():
    graphiti = _G()
    asyncio.run(finalize_episode_identity(
        graphiti, episode_uuid="e1", group_id="g", fingerprint="f",
        claim_token="t", user_id="velan", origin_class="owner"))
    query, params = graphiti.driver.calls[-1]
    assert "(e.origin_class IS NULL OR $origin_rank <=" in query
    assert params["origin_rank"] == 3


def test_instance_id_rejects_bidi_and_surrogate_request(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan\u202e")
    with pytest.raises(RuntimeError):
        instance.get_instance_user_id()
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    with pytest.raises(PermissionError):
        instance.require_instance_user_id("velan\ud800")
    assert instance.require_instance_user_id("velan") == "velan"


def test_graphiti_client_rejects_whitespace_env_and_string_force_new(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", " ")
    monkeypatch.setenv("NEO4J_USER", " ")
    monkeypatch.setenv("NEO4J_PASSWORD", " ")
    with pytest.raises(RuntimeError):
        gc.get_graphiti_client()
    with pytest.raises(TypeError):
        gc.get_graphiti_client(force_new="false")


def test_embedder_rejects_string_bool_and_nonfinite_vectors(monkeypatch):
    async def fake_batch(texts):
        return fake_batch.vectors

    monkeypatch.setattr(gc, "get_embedding_batch", fake_batch)
    embedder = gc.CustomEmbedder()
    for vectors in (["abcd", "efgh"], [[True, 0.1], [0.1, 0.2]],
                    [[math.nan], [0.1]], [[math.inf], [0.1]], [[], []]):
        fake_batch.vectors = vectors
        with pytest.raises(RuntimeError):
            asyncio.run(embedder.create_batch(["a", "b"]))
    fake_batch.vectors = [(1, 0.5), [0, 2]]
    assert asyncio.run(embedder.create_batch(["a", "b"])) == [[1.0, 0.5], [0.0, 2.0]]


def test_memory_ops_rejects_lookalike_user_and_scope():
    with pytest.raises(ValueError):
        MemoryOps(object(), "velan\u202e")
    with pytest.raises(ValueError):
        MemoryOps(object(), "velan\nadmin")
    ops = MemoryOps(object(), " velan ")
    assert ops.user_id == "velan"
    with pytest.raises(ValueError):
        ops._resolve_scopes(["personal\u200b"])
