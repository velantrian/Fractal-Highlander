"""Embedding cache: correctness under corruption, batching, non-blocking save."""
import asyncio
import json
import time

import pytest

import core.embeddings as emb
from core.embeddings import CacheEntry, EmbeddingCache
from core.text_utils import fingerprint


class FakeClient:
    """50 ms per provider call, regardless of batch size."""

    def __init__(self, delay=0.05):
        self.calls = []
        outer = self

        class _Emb:
            async def create(self, input, model):
                outer.calls.append(list(input))
                await asyncio.sleep(delay)
                data = [
                    type("D", (), {"embedding": [float(len(t))], "index": i})()
                    for i, t in enumerate(input)
                ]
                return type("R", (), {"data": data})()

        self.embeddings = _Emb()


@pytest.fixture
def fresh_cache(tmp_path, monkeypatch):
    cache = EmbeddingCache(max_size=100, cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()
    return cache


@pytest.mark.asyncio
async def test_naive_datetime_and_corrupt_entry_do_not_poison_cache(tmp_path):
    from datetime import datetime, timezone

    naive_now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({
        "good|m": {"embedding": [1.0], "created_at": naive_now},
        "bad|m": {"embedding": "nope", "created_at": naive_now},
        # Future-dated (hand-edited file / clock jump): must expire, not
        # become an immortal entry that outlives every TTL.
        "future|m": {"embedding": [2.0], "created_at": "2999-01-01T00:00:00"},
        "junk|m": 42,
    }))
    cache = EmbeddingCache(max_size=10, cache_file=path)
    assert await cache.get("good|m") == [1.0]
    assert await cache.get("bad|m") is None
    assert await cache.get("future|m") is None


@pytest.mark.asyncio
async def test_update_at_capacity_evicts_nobody_and_copies(tmp_path):
    cache = EmbeddingCache(max_size=3, cache_file=tmp_path / "c.json")
    for key in "abc":
        await cache.set(key, [1.0])
    await cache.set("c", [2.0])
    assert list(cache._cache) == ["a", "b", "c"]
    vector = await cache.get("c")
    vector.append(99.0)
    assert await cache.get("c") == [2.0]


@pytest.mark.asyncio
async def test_cached_vector_usable_without_client(fresh_cache, monkeypatch):
    monkeypatch.setattr(emb, "get_async_client", lambda: None)
    await fresh_cache.set(f"{fingerprint('привет')}|m", [0.5])
    assert await emb.get_embedding("привет", model="m") == [0.5]
    assert await emb.get_embedding("нет в кэше", model="m") is None


@pytest.mark.asyncio
async def test_batch_is_one_call_for_unique_misses(fresh_cache, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(emb, "get_async_client", lambda: client)
    start = time.perf_counter()
    out = await emb.get_embedding_batch(["aa", "bbb", "aa", "", "cccc"])
    elapsed = time.perf_counter() - start
    assert out == [[2.0], [3.0], [2.0], None, [4.0]]
    assert client.calls == [["aa", "bbb", "cccc"]]  # one round-trip
    assert elapsed < 0.15  # not 3 x 50 ms sequential
    out[0].append(9.0)
    assert out[2] == [2.0]  # duplicates are independent copies


@pytest.mark.asyncio
async def test_concurrent_same_text_shares_one_call(fresh_cache, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(emb, "get_async_client", lambda: client)
    out = await asyncio.gather(*(
        emb.get_embedding("один текст", model="m") for _ in range(5)))
    assert out == [[10.0]] * 5
    assert len(client.calls) == 1


@pytest.mark.asyncio
async def test_save_does_not_block_event_loop(tmp_path):
    cache = EmbeddingCache(max_size=10000, cache_file=tmp_path / "c.json")
    cache._loaded = True
    for i in range(800):
        cache._cache[f"k{i}"] = CacheEntry(embedding=[0.123456] * 1536)
    cache._dirty = True
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    try:
        await cache.save()
    finally:
        task.cancel()
    assert ticks >= 5  # loop kept running during serialisation
    assert not cache._dirty
    reloaded = EmbeddingCache(max_size=10000, cache_file=tmp_path / "c.json")
    assert await reloaded.get("k799") == [0.123456] * 1536
    assert not (tmp_path / "c.json.tmp").exists()
