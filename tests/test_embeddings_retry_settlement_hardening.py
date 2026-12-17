"""CD/CG embeddings, CE rate-limit retry, CF/CH settlement hardening.

Probes (2026-12-15 03:34 pass) found: NaN/inf/bool/text vectors cached and
persisted as invalid JSON, garbage max_size/ttl crashing or immortal
future-dated entries, a bare string batch embedding char-by-char, log
forging via op_name/request_id, backoff OverflowError masking the rate
limit, hour hints parsed as minutes or dropped, a padded repeat of a
settlement decision hashing as a different decision, and corrupt audit
proof crashing explain_settlement.
"""
import asyncio
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError

import core.embeddings as emb
from core.embeddings import CacheEntry, EmbeddingCache
from core.rate_limit_retry import _provider_hint_seconds, with_rate_limit_retry
from core.settlement import decision_hash, explain_settlement, settle_unsettled_write
from core.text_utils import fingerprint


# --- CD/CG: embeddings ---------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("vector", [
    [float("nan")], [float("inf"), 1.0], [True, False], "abc", [], ["1", 2],
    [None], {"a": 1}, 42, None,
])
async def test_cache_rejects_poisoned_vectors(tmp_path, vector):
    cache = EmbeddingCache(max_size=10, cache_file=tmp_path / "c.json")
    with pytest.raises(ValueError):
        await cache.set("k|m", vector)
    assert await cache.get("k|m") is None


@pytest.mark.asyncio
async def test_poisoned_cache_file_entries_are_skipped(tmp_path):
    path = tmp_path / "c.json"
    now = datetime.now(timezone.utc).isoformat()
    # NaN/Infinity are not valid JSON but Python's json reads them back.
    path.write_text(
        '{"nan|m": {"embedding": [NaN, 1.0], "created_at": "%s"},'
        ' "inf|m": {"embedding": [Infinity], "created_at": "%s"},'
        ' "future|m": {"embedding": [1.0], "created_at": "2999-01-01T00:00:00+00:00"},'
        ' "good|m": {"embedding": [0.5], "created_at": "%s"}}' % (now, now, now))
    cache = EmbeddingCache(max_size=10, cache_file=path)
    assert await cache.get("nan|m") is None
    assert await cache.get("inf|m") is None
    assert await cache.get("future|m") is None  # not immortal
    assert await cache.get("good|m") == [0.5]


@pytest.mark.parametrize("kwargs", [
    {"max_size": 0}, {"max_size": -1}, {"max_size": True}, {"max_size": 2.5},
    {"max_size": "10"}, {"ttl_hours": float("nan")}, {"ttl_hours": float("inf")},
    {"ttl_hours": -1}, {"ttl_hours": True}, {"ttl_hours": "x"},
])
def test_cache_rejects_garbage_bounds(tmp_path, kwargs):
    with pytest.raises(ValueError):
        EmbeddingCache(cache_file=tmp_path / "c.json", **kwargs)


def test_is_expired_fails_closed_on_garbage_ttl():
    entry = CacheEntry(embedding=[1.0])
    assert entry.is_expired(float("nan")) is True
    assert entry.is_expired("x") is True
    future = CacheEntry(
        embedding=[1.0],
        created_at=datetime.now(timezone.utc) + timedelta(days=365))
    assert future.is_expired(1) is True


@pytest.mark.asyncio
async def test_embedding_inputs_are_typed(tmp_path, monkeypatch):
    cache = EmbeddingCache(max_size=10, cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    with pytest.raises(TypeError):
        await emb.get_embedding(123)
    with pytest.raises(TypeError):
        await emb.get_embedding_batch("abc")  # not char-by-char
    with pytest.raises(TypeError):
        await emb.get_embedding_batch([123])
    with pytest.raises(ValueError):
        await emb.get_embedding("текст", model=123)
    with pytest.raises(ValueError):
        await cache.set(["unhashable"], [1.0])
    with pytest.raises(ValueError):
        await cache.get(None)


def test_nfc_nfd_share_one_cache_key():
    assert fingerprint("café") == fingerprint("café")


@pytest.mark.asyncio
async def test_provider_poisoned_vector_is_none_not_cached(tmp_path, monkeypatch):
    cache = EmbeddingCache(max_size=10, cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()

    class _Emb:
        async def create(self, input, model):
            data = [type("D", (), {"embedding": [float("nan")], "index": 0})(),
                    type("D", (), {"embedding": [9.0], "index": 0})()]  # dup index
            return type("R", (), {"data": data})()

    client = type("C", (), {"embeddings": _Emb()})()
    monkeypatch.setattr(emb, "get_async_client", lambda: client)
    assert await emb.get_embedding("текст", model="m") is None
    assert cache.stats()["size"] == 0


# --- CE/CH: rate-limit retry ----------------------------------------------

def _err(message="slow down", headers=None):
    e = GraphitiRateLimitError(message)
    if headers is not None:
        e.response = type("R", (), {"headers": headers})()
    return e


def test_hint_hours_and_garbage():
    assert _provider_hint_seconds(_err("try again in 1h30m")) == pytest.approx(5400)
    assert _provider_hint_seconds(_err("try again in 1 hour")) == pytest.approx(3600)
    assert _provider_hint_seconds(_err("try again in 2 hours")) == pytest.approx(7200)
    assert _provider_hint_seconds(_err("try again in 1.5.2s")) is None
    # Overflowing hint is a very long wait, never "no hint" (early retry).
    assert _provider_hint_seconds(_err("try again in " + "9" * 400 + "m")) == math.inf
    assert _provider_hint_seconds(_err("x", {"retry-after": b"5"})) is None
    assert _provider_hint_seconds(_err("x", {"retry-after": True})) is None


def test_hint_http_date():
    when = datetime.now(timezone.utc) + timedelta(seconds=120)
    raw = when.strftime("%a, %d %b %Y %H:%M:%S GMT")
    hint = _provider_hint_seconds(_err("x", {"retry-after": raw}))
    assert hint is not None and 100 < hint <= 120


def test_hint_hostile_error_object_does_not_mask_limit():
    class Evil(GraphitiRateLimitError):
        @property
        def response(self):
            raise RuntimeError("boom")

    assert _provider_hint_seconds(Evil("try again in 5s")) == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_backoff_overflow_never_masks_rate_limit():
    async def fake_sleep(seconds):
        pass

    op = AsyncMock(side_effect=GraphitiRateLimitError("limit"))
    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep), \
            patch("core.rate_limit_retry.random.random", return_value=0.0):
        with pytest.raises(GraphitiRateLimitError):
            # Bounds stay inside the 10**12 hard ceiling added
            # 2026-12-17 (1e308 is now an honest ValueError, covered
            # in test_rate_limit_retry_baseexception_mapping_hardening);
            # within the ceiling, huge backoff must still surface the
            # rate limit, never OverflowError.
            await with_rate_limit_retry(
                lambda: op(), op_name="x", max_attempts=100000,
                base_sleep=1e12, max_sleep=1e12, max_total_sleep=1e12)
    assert op.call_count < 100000  # budget stopped it, not OverflowError


@pytest.mark.asyncio
async def test_log_forging_is_neutralised(caplog):
    async def fake_sleep(seconds):
        pass

    op = AsyncMock(side_effect=[GraphitiRateLimitError("limit\nFORGED"), "ok"])
    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep), \
            patch("core.rate_limit_retry.random.random", return_value=0.0), \
            caplog.at_level(logging.WARNING, logger="core.rate_limit_retry"):
        assert await with_rate_limit_retry(
            lambda: op(), op_name="op\nFAKE", request_id="r\r\nFAKE2") == "ok"
    for record in caplog.records:
        assert "\n" not in record.getMessage()
        assert "\r" not in record.getMessage()


# --- CF/CH: settlement ------------------------------------------------------

def test_decision_hash_repeat_with_padding_is_same_decision():
    a = decision_hash("chat", "k", "g", "no_write", "alice",
                      "operator_attestation", "ref-12345", [])
    b = decision_hash("chat", "k", "g", "no_write", " alice ",
                      "operator_attestation", " ref-12345 ", [])
    assert a == b
    with pytest.raises(ValueError):
        decision_hash("chat", "k", "g", "contained", "alice", None, None, "ab")
    with pytest.raises(ValueError):
        decision_hash("chat", "k", "g", "contained", "alice", None, None, [1, "a"])


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, fn):
        self.driver = type("D", (), {
            "execute_query": lambda self_, q, **kw: self._run(fn, q, kw)})()
        self._fn = fn

    async def _run(self, fn, q, kw):
        return _Res(fn(q, kw))


@pytest.mark.asyncio
async def test_settle_rejects_garbage_before_any_query():
    empty = _G(lambda q, kw: [])
    r = await settle_unsettled_write(
        empty, kind="chat", key="k", group_id="g", outcome="contained",
        decided_by="alice", episode_uuids="uuid-1")
    assert r["refused"] == "bad_uuid_list"
    r = await settle_unsettled_write(
        empty, kind="chat", key=["k"], group_id="g", outcome="no_write",
        decided_by="alice", basis_kind="operator_attestation",
        evidence_ref="ref-12345")
    assert r["refused"] == "bad_request"


@pytest.mark.asyncio
async def test_explain_corrupt_audit_verifies_nothing_and_never_crashes():
    def corrupt(q, kw):
        if "properties" in q:
            return [{"a": {"outcome": "contained", "group_id": "g",
                           "link_proof": "{not json"}}]
        return []

    out = await explain_settlement(_G(corrupt), kind="chat", key="k")
    assert out["basis_verified"] is False
    out = await explain_settlement(_G(lambda q, kw: []), kind="bogus", key="k")
    assert out["refused"] == "bad_request"
