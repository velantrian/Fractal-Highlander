"""Embedding bounds: config ceilings must hold on direct calls too.

Probed 2026-12-15: ttl_hours=1e308 crashed is_expired (OverflowError),
created_at='2020' crashed AttributeError, a 100k-char newline model and
a 1M-char key were accepted (log forgery), a 5M-char text went to the
provider, and 5,000 batch misses fanned out to 40 concurrent calls.
"""
import asyncio
import json

import pytest

from core import embeddings as emb


def test_ctor_ceilings(tmp_path):
    for kwargs in ({"max_size": 10**18}, {"max_size": 50_001},
                   {"ttl_hours": 1e308}, {"ttl_hours": 8761}):
        with pytest.raises(ValueError):
            emb.EmbeddingCache(cache_file=tmp_path / "c.json", **kwargs)
    emb.EmbeddingCache(max_size=50_000, ttl_hours=8760,
                       cache_file=tmp_path / "c.json")


def test_is_expired_garbage_never_crashes():
    assert emb.CacheEntry([0.1]).is_expired(1e308) is True
    assert emb.CacheEntry([0.1], created_at="2020").is_expired(1) is True
    assert emb.CacheEntry([0.1], created_at=None).is_expired(1) is True


def test_key_and_model_inert_bounded():
    for bad in ("k" * 1025, "a\nFORGED", "a\u200bb", "a b", ""):
        with pytest.raises(ValueError):
            emb._validate_key(bad)
    assert emb._validate_key("abc|model-1")
    for bad in ("m" * 257, "m\nFORGED", "m\u202eodel", "two words"):
        with pytest.raises(ValueError):
            emb._validate_model(bad)
    assert emb._validate_model(" text-embedding-3-small ") == \
        "text-embedding-3-small"


def test_text_and_batch_ceilings(monkeypatch, tmp_path):
    monkeypatch.setattr(emb, "_cache", emb.EmbeddingCache(
        max_size=10, cache_file=tmp_path / "c.json"))
    with pytest.raises(ValueError):
        asyncio.run(emb.get_embedding("x" * 100_001))
    with pytest.raises(ValueError):
        asyncio.run(emb.get_embedding_batch(["t"] * 10_001))


def test_batch_fanout_bounded(monkeypatch, tmp_path):
    monkeypatch.setattr(emb, "_cache", emb.EmbeddingCache(
        max_size=10_000, cache_file=tmp_path / "c.json"))
    state = {"now": 0, "peak": 0}

    async def fake(texts, model):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return [[0.1]] * len(texts)

    monkeypatch.setattr(emb, "_fetch_embeddings", fake)
    out = asyncio.run(emb.get_embedding_batch(
        [f"t{i}" for i in range(2000)]))
    assert len(out) == 2000 and all(v == [0.1] for v in out)
    assert state["peak"] <= emb._BATCH_CONCURRENCY


def test_oversized_cache_file_ignored(monkeypatch, tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"k|m": [0.1]}), encoding="utf-8")
    monkeypatch.setattr(emb, "MAX_CACHE_FILE_BYTES", 4)
    cache = emb.EmbeddingCache(max_size=10, cache_file=path)
    assert asyncio.run(cache.get("k|m")) is None
