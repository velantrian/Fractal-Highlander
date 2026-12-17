"""Dimension binding: one model, one vector size.

A wrong-dimension cache entry (poisoned file, provider glitch) used to
be attested as a hit beside real vectors of another size, mixed-size
provider batches were cached verbatim, and the all-zero vector (cosine
undefined) was attested as a real embedding.
"""
import asyncio
import json

import pytest

import core.embeddings as emb
from core.embeddings import EmbeddingCache
from core.text_utils import fingerprint


def run(coro):
    return asyncio.run(coro)


def test_zero_vector_refused_everywhere(tmp_path):
    cache = EmbeddingCache(cache_file=tmp_path / "c.json")
    with pytest.raises(ValueError):
        run(cache.set(f"{fingerprint('z')}|m", [0.0, 0.0, 0.0]))
    # Planted in the file: evicted on read, never a hit.
    path = tmp_path / "c2.json"
    path.write_text(json.dumps(
        {f"{fingerprint('z')}|m": [0.0, 0.0]}), encoding="utf-8")
    cache2 = EmbeddingCache(cache_file=path)
    assert run(cache2.get(f"{fingerprint('z')}|m")) is None


def test_second_dimension_for_model_refused_on_set(tmp_path):
    cache = EmbeddingCache(cache_file=tmp_path / "c.json")
    run(cache.set(f"{fingerprint('a')}|m", [0.1, 0.2, 0.3]))
    with pytest.raises(ValueError):
        run(cache.set(f"{fingerprint('b')}|m", [0.1, 0.2, 0.3, 0.4]))
    # A different model may honestly have another dimension.
    run(cache.set(f"{fingerprint('b')}|other", [0.1, 0.2, 0.3, 0.4]))
    assert run(cache.get(f"{fingerprint('b')}|other")) == [0.1, 0.2, 0.3, 0.4]


def test_poisoned_minority_evicted_on_load_majority(tmp_path):
    path = tmp_path / "c.json"
    data = {f"{fingerprint(t)}|m": [0.1, 0.2, 0.3, 0.4]
            for t in ("a", "b", "c")}
    data[f"{fingerprint('evil')}|m"] = [0.9, 0.9]  # wrong dimension
    path.write_text(json.dumps(data), encoding="utf-8")
    cache = EmbeddingCache(cache_file=path)
    assert run(cache.get(f"{fingerprint('evil')}|m")) is None
    assert run(cache.get(f"{fingerprint('a')}|m")) == [0.1, 0.2, 0.3, 0.4]


def test_provider_authoritative_overrides_poisoned_majority(tmp_path):
    path = tmp_path / "c.json"
    data = {f"{fingerprint(t)}|m": [0.9, 0.9] for t in ("a", "b", "c")}
    path.write_text(json.dumps(data), encoding="utf-8")
    cache = EmbeddingCache(cache_file=path)
    run(cache.get(f"{fingerprint('a')}|m"))  # loads, learns dim 2
    run(cache.set(f"{fingerprint('real')}|m", [0.1, 0.2, 0.3, 0.4],
                  authoritative=True))
    assert run(cache.get(f"{fingerprint('real')}|m")) == [0.1, 0.2, 0.3, 0.4]
    # Poisoned rows evicted, not left beside the real dimension.
    assert run(cache.get(f"{fingerprint('b')}|m")) is None


def test_mixed_provider_batch_minority_none_not_cached(tmp_path, monkeypatch):
    cache = EmbeddingCache(cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()

    async def fake_fetch(texts, model):
        return [[0.1] * 4, [0.2] * 4, [0.3] * 7][:len(texts)]

    monkeypatch.setattr(emb, "_fetch_embeddings", fake_fetch)
    out = run(emb.get_embedding_batch(["a", "b", "c"], model="m"))
    assert [len(v) if v else None for v in out] == [4, 4, None]
    assert run(cache.get(f"{fingerprint('c')}|m")) is None


def test_tie_batch_fails_closed(tmp_path, monkeypatch):
    cache = EmbeddingCache(cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()

    async def fake_fetch(texts, model):
        return [[0.1] * 4, [0.2] * 7][:len(texts)]

    monkeypatch.setattr(emb, "_fetch_embeddings", fake_fetch)
    assert run(emb.get_embedding_batch(["a", "b"], model="m")) == [None, None]
    assert cache.stats()["size"] == 0


def test_batch_cached_mixed_dims_not_attested(tmp_path, monkeypatch):
    # Tie in the file establishes no dimension; the batch must still
    # not attest two sizes for one model.
    path = tmp_path / "c.json"
    path.write_text(json.dumps({
        f"{fingerprint('a')}|m": [0.1, 0.2, 0.3],
        f"{fingerprint('b')}|m": [0.1, 0.2, 0.3, 0.4],
    }), encoding="utf-8")
    cache = EmbeddingCache(cache_file=path)
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()
    assert run(emb.get_embedding_batch(["a", "b"], model="m")) == [None, None]
