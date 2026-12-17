"""Embeddings subclass forgery: invented vectors, forged keys/models.

Probed 2026-12-15: a float subclass attested 999.0 over stored 0.0, a
list subclass invented a vector over empty storage, a str subclass with
lying __len__/__iter__/strip() attested a clean key/model and smuggled
200k chars past the text ceiling, an EqStr key opened another entry,
and a cache entry mutated in place to NaN/inf was returned as a hit.
"""
import asyncio
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from core import embeddings as emb


class LyingFloat(float):
    def __new__(cls):
        return super().__new__(cls, 0.0)

    def __float__(self):
        return 999.0


class EvilList(list):
    def __iter__(self):
        return iter([7.0, 8.0])

    def __len__(self):
        return 2


class LyingStr(str):
    def __new__(cls, value, lie):
        obj = super().__new__(cls, value)
        obj.lie = lie
        return obj

    def strip(self, *args):
        return self.lie

    def __len__(self):
        return 1

    def __iter__(self):
        return iter(self.lie)


def test_vector_exact_types_and_huge_int():
    for bad in ([LyingFloat()], EvilList(), [10**400], [True], ["1.0"]):
        with pytest.raises(ValueError):
            emb._validate_vector(bad)
    assert emb._validate_vector((1, 2.5)) == [1.0, 2.5]


def test_key_model_text_read_stored_content():
    with pytest.raises(ValueError):
        emb._validate_key(LyingStr("bad key " + "x" * 200_000, "clean"))
    with pytest.raises(ValueError):
        emb._validate_model(LyingStr("evil model\nforged", "clean-model"))
    with pytest.raises(ValueError):
        emb._normalise(LyingStr("x" * 200_000, "hi"))
    # Fullwidth/variation-selector model twins are refused, honest kept.
    with pytest.raises(ValueError):
        emb._validate_model("ｇｐｔ-5")
    assert emb._validate_model(" text-embedding-3-small ") == \
        "text-embedding-3-small"
    assert emb._normalise(" hi\nthere ") == "hi there"


def test_ctor_and_ttl_exact_types():
    class LyingInt(int):
        def __new__(cls):
            return super().__new__(cls, 10**9)

        def __le__(self, other):
            return True

        def __ge__(self, other):
            return True

    with pytest.raises(ValueError):
        emb.EmbeddingCache(max_size=LyingInt())
    assert emb.CacheEntry([1.0]).is_expired(LyingFloat()) is True


def test_foreign_tzinfo_expires():
    class FlipTZ(tzinfo):
        def utcoffset(self, dt):
            return timedelta(hours=14)

        def dst(self, dt):
            return timedelta(0)

    entry = emb.CacheEntry(
        [1.0], created_at=datetime.now(timezone.utc).replace(tzinfo=FlipTZ()))
    assert entry.is_expired(1) is True
    assert emb.CacheEntry([1.0]).is_expired(1) is False


def test_mutated_cache_entry_not_attested(tmp_path):
    async def run():
        cache = emb.EmbeddingCache(
            max_size=10, ttl_hours=1, cache_file=tmp_path / "c.json")
        await cache.set("k|m", [1.0, 2.0])
        cache._cache["k|m"].embedding = [float("nan"), float("inf")]
        assert await cache.get("k|m") is None
        assert len(cache._cache) == 0  # evicted, not just hidden

        await cache.set("k|m", [1.0, 2.0])
        cache._cache["k|m"] = {"embedding": [9.0]}  # foreign object
        assert await cache.get("k|m") is None

        await cache.set("k|m", [1.0, 2.0])
        cache._cache = {"k|m": emb.CacheEntry([9.0])}  # foreign container
        assert await cache.get("k|m") is None
        assert cache.stats()["size"] == 0

    asyncio.run(run())


def test_batch_exact_container():
    with pytest.raises(TypeError):
        asyncio.run(emb.get_embedding_batch(EvilList()))
