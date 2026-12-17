"""Embeddings separator twins / dims pruning / fan-out (2026-12-16).

Strazh probe: dash/dot/digit/pipe/underscore twins minted parallel
model partitions; __class__ spoof leaked raw TypeError; _model_dims
grew unbounded and stale-bound after eviction; majority filter was
quadratic; 60 single misses opened 60 provider calls; one batch chunk
carried ~12.8M chars; evil tzinfo crashed save; stats attested mutated
max_size=10**9/ttl=inf; planted .tmp symlink overwrote its victim.
"""
import asyncio
import datetime
import os
import time

import pytest

from core import embeddings as emb


@pytest.mark.parametrize("twin", [
    "gpt\u20105", "gpt\u20275", "gpt\u0664", "openai\u00a6gpt",
    "gpt\u02cd5", "openai\u2216gpt", "gpt\u20115", "gpt\u00b75",
])
def test_model_separator_dot_digit_twins_refused(twin):
    with pytest.raises(ValueError):
        emb._validate_model(twin)
    with pytest.raises(ValueError):
        emb._validate_key(f"abc|{twin}")


def test_honest_model_names_still_pass():
    assert emb._validate_model("text-embedding-3-small")
    assert emb._validate_model("gpt-5.1") == "gpt-5.1"
    assert emb._validate_key("abc|gpt-5.1")


def test_class_spoof_refused_cleanly():
    class FakeStr:
        __class__ = str

    for fn in (emb._validate_model, emb._validate_key, emb._normalise):
        with pytest.raises(ValueError):
            fn(FakeStr())


def test_model_dims_pruned_and_stale_binding_forgotten(tmp_path):
    async def run():
        cache = emb.EmbeddingCache(
            max_size=3, ttl_hours=1, cache_file=tmp_path / "c.json")
        cache._loaded = True
        for i in range(200):
            await cache.set(f"k{i}|model{i}", [1.0])
        assert cache.stats()["size"] == 3
        assert len(cache._model_dims) <= 3

        cache2 = emb.EmbeddingCache(
            max_size=2, ttl_hours=1, cache_file=tmp_path / "c2.json")
        cache2._loaded = True
        await cache2.set("a|m", [1.0])
        await cache2.set("x|o", [1.0])
        await cache2.set("y|p", [1.0])  # evicts the only m row
        assert "m" not in cache2._model_dims
        await cache2.set("c|m", [1.0, 2.0])  # honest new dimension

    asyncio.run(run())


def test_majority_dim_filter_linear_and_strict():
    vectors = [range(d) for d in range(8000)]
    start = time.perf_counter()
    assert emb._majority_dim_filter(vectors) == [None] * 8000
    assert time.perf_counter() - start < 0.5
    kept = emb._majority_dim_filter([[1.0], [2.0], [1.0, 2.0], None])
    assert kept == [[1.0], [2.0], None, None]


def test_single_and_batch_share_provider_bound(tmp_path, monkeypatch):
    async def run():
        cache = emb.EmbeddingCache(
            max_size=1000, ttl_hours=1, cache_file=tmp_path / "c.json")
        cache._loaded = True
        monkeypatch.setattr(emb, "_cache", cache)
        active = peak = 0
        payloads = []

        async def fake_fetch(texts, model):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            payloads.append(sum(len(t) for t in texts))
            await asyncio.sleep(0.01)
            active -= 1
            return [[1.0] for _ in texts]

        monkeypatch.setattr(emb, "_fetch_embeddings", fake_fetch)
        await asyncio.gather(*(
            emb.get_embedding(f"unique text {i}", model="m1")
            for i in range(40)))
        assert peak <= emb._PROVIDER_CONCURRENCY

        payloads.clear()
        out = await emb.get_embedding_batch(
            [f"{i} " + "x" * 99_990 for i in range(16)], model="m1")
        assert all(v == [1.0] for v in out)
        assert payloads and max(payloads) <= emb.MAX_BATCH_CHUNK_CHARS

    asyncio.run(run())


def test_save_evil_tz_evicted_and_stats_bounds_healed(tmp_path):
    async def run():
        cache = emb.EmbeddingCache(
            max_size=10, ttl_hours=1, cache_file=tmp_path / "c.json")
        cache._loaded = True
        await cache.set("good|m", [1.0])

        class EvilTZ(datetime.tzinfo):
            def utcoffset(self, dt):
                raise RuntimeError("tz SECRET")

        cache._cache["bad|m"] = emb.CacheEntry(
            embedding=[1.0],
            created_at=datetime.datetime(2026, 1, 1, tzinfo=EvilTZ()))
        cache._dirty = True
        await cache.save()  # must not raise
        assert "bad|m" not in cache._cache
        assert await cache.get("good|m") == [1.0]

        cache.max_size = 10 ** 9
        cache.ttl_hours = float("inf")
        stats = cache.stats()
        assert stats["max_size"] <= emb.MAX_CACHE_SIZE
        assert stats["ttl_hours"] is None

    asyncio.run(run())


def test_tmp_symlink_victim_untouched(tmp_path):
    async def run():
        victim = tmp_path / "victim.txt"
        victim.write_text("VICTIM ORIGINAL")
        cache_file = tmp_path / "cache.json"
        os.symlink(victim, tmp_path / "cache.json.tmp")
        cache = emb.EmbeddingCache(
            max_size=10, ttl_hours=1, cache_file=cache_file)
        cache._loaded = True
        await cache.set("k|m", [1.0])
        cache._dirty = True
        await cache.save()
        assert victim.read_text() == "VICTIM ORIGINAL"
        assert not cache_file.is_symlink()
        assert '"k|m"' in cache_file.read_text()

    asyncio.run(run())
