"""_get_cache must honour current env bounds, not first-build config.

Probe 2026-12-16: singleton built once from lru-cached get_config();
shrinking EMBEDDING_CACHE_MAX_SIZE/TTL, setting an invalid value, or
removing the vars all silently kept the old bounds (HOLES 4/4).
"""
import pytest

import core.embeddings as emb


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("EMBEDDING_CACHE_MAX_SIZE", raising=False)
    monkeypatch.delenv("EMBEDDING_CACHE_TTL_HOURS", raising=False)
    cache = emb.EmbeddingCache(
        max_size=100, ttl_hours=168, cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    return cache


def test_shrink_max_size_applies_and_evicts_lru(_isolated, monkeypatch):
    for i in range(10):
        _isolated._cache[f"k{i}|m"] = emb.CacheEntry([0.5])
    monkeypatch.setenv("EMBEDDING_CACHE_MAX_SIZE", "5")
    got = emb._get_cache()
    assert got is _isolated
    assert got.max_size == 5
    assert list(got._cache) == [f"k{i}|m" for i in range(5, 10)]
    assert got._dirty is True
    assert got.stats()["max_size"] == 5
    assert got.stats()["size"] == 5


def test_shrink_ttl_applies(_isolated, monkeypatch):
    monkeypatch.setenv("EMBEDDING_CACHE_TTL_HOURS", "1")
    assert emb._get_cache().ttl_hours == 1


def test_grow_applies_without_evicting(_isolated, monkeypatch):
    _isolated._cache["k|m"] = emb.CacheEntry([0.5])
    monkeypatch.setenv("EMBEDDING_CACHE_MAX_SIZE", "50000")
    monkeypatch.setenv("EMBEDDING_CACHE_TTL_HOURS", "8760")
    got = emb._get_cache()
    assert (got.max_size, got.ttl_hours) == (50000, 8760)
    assert list(got._cache) == ["k|m"]


def test_removal_returns_to_defaults(_isolated):
    got = emb._get_cache()
    assert (got.max_size, got.ttl_hours) == (10000, 168)


@pytest.mark.parametrize("bad", [
    "0", "-1", "50001", "999999999", "", " ", "abc", "1_000",
    "١٠٠", "10.0", "1e3", "１００",
])
def test_invalid_max_size_refused_without_echo(_isolated, monkeypatch, bad):
    monkeypatch.setenv("EMBEDDING_CACHE_MAX_SIZE", bad)
    with pytest.raises(ValueError) as exc:
        emb._get_cache()
    if len(bad.strip()) > 2:  # short values occur inside "1..50000"
        assert bad not in str(exc.value)
    assert _isolated.max_size == 100  # untouched on refusal


@pytest.mark.parametrize("bad", ["0", "8761", "inf", "nan"])
def test_invalid_ttl_refused(_isolated, monkeypatch, bad):
    monkeypatch.setenv("EMBEDDING_CACHE_TTL_HOURS", bad)
    with pytest.raises(ValueError):
        emb._get_cache()
    assert _isolated.ttl_hours == 168


def test_padded_and_plus_spellings_accepted(_isolated, monkeypatch):
    monkeypatch.setenv("EMBEDDING_CACHE_MAX_SIZE", " +42 ")
    assert emb._get_cache().max_size == 42


def test_foreign_singleton_replaced_not_attested(monkeypatch, tmp_path):
    monkeypatch.setattr(emb, "_cache", object())
    got = emb._get_cache()
    assert type(got) is emb.EmbeddingCache
    assert (got.max_size, got.ttl_hours) == (10000, 168)


def test_unchanged_bounds_keep_entries_and_clean_flag(_isolated, monkeypatch):
    monkeypatch.setenv("EMBEDDING_CACHE_MAX_SIZE", "100")
    monkeypatch.setenv("EMBEDDING_CACHE_TTL_HOURS", "168")
    _isolated._cache["k|m"] = emb.CacheEntry([0.5])
    got = emb._get_cache()
    assert list(got._cache) == ["k|m"]
    assert got._dirty is False
