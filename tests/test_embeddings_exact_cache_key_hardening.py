"""Embedding cache key must not be coarser than the provider input.

Probed 2026-12-16: the cache key was fingerprint(text)|model, and
fingerprint() casefolds, folds ё->е, applies NFKC and collapses
whitespace, while _normalise() sends case/ё/compat forms verbatim to
the provider. "US"/"us", "все"/"всё", "E=mc²"/"E=mc2" therefore shared
one cache key (and one inflight task / batch slot): the second text
never reached the provider and silently inherited the first text's
vector, order-dependently. The key is now an exact hash of the
normalised text (canonical NFC equivalence only) under a versioned
prefix, so pre-fix entries orphan instead of serving merged vectors.
"""
import hashlib

import pytest

import core.embeddings as emb
from core.embeddings import EmbeddingCache
from core.text_utils import fingerprint

PAIRS = [
    ("US", "us"),
    ("IT department", "it department"),
    ("Polish", "polish"),
    ("все", "всё"),
    ("E=mc²", "E=mc2"),
    ("March", "march"),
    ("AIDS", "aids"),
    ("a  b", "a b"),
]


def _install(tmp_path, monkeypatch):
    cache = EmbeddingCache(max_size=100, cache_file=tmp_path / "c.json")
    monkeypatch.setattr(emb, "_cache", cache)
    emb._inflight.clear()
    seen = []

    class _Emb:
        async def create(self, input, model):
            texts = input if isinstance(input, list) else [input]
            seen.extend(texts)
            data = []
            for i, t in enumerate(texts):
                h = hashlib.sha256(t.encode("utf-8")).digest()
                data.append(type("D", (), {
                    "embedding": [float(h[0]), float(h[1]), 1.0],
                    "index": i})())
            return type("R", (), {"data": data})()

    client = type("C", (), {"embeddings": _Emb()})()
    monkeypatch.setattr(emb, "get_async_client", lambda: client)
    return cache, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", PAIRS)
async def test_distinct_texts_get_distinct_vectors(tmp_path, monkeypatch, a, b):
    _, seen = _install(tmp_path, monkeypatch)
    va = await emb.get_embedding(a, model="m")
    vb = await emb.get_embedding(b, model="m")
    assert seen == [a, b]  # both reached the provider
    assert va != vb


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [("US", "us"), ("us", "US")])
async def test_batch_positions_not_order_dependent(tmp_path, monkeypatch, order):
    _, seen = _install(tmp_path, monkeypatch)
    res = await emb.get_embedding_batch(list(order), model="m")
    assert sorted(seen) == sorted(order)
    assert res[0] != res[1]
    # Each position carries its own text's vector, whichever came first.
    expect = {}
    for t in order:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        expect[t] = [float(h[0]), float(h[1]), 1.0]
    assert res == [expect[t] for t in order]


@pytest.mark.asyncio
async def test_identical_and_canonical_twin_share_one_call(
        tmp_path, monkeypatch):
    _, seen = _install(tmp_path, monkeypatch)
    va = await emb.get_embedding("hello", model="m")
    assert await emb.get_embedding("hello", model="m") == va
    vc = await emb.get_embedding("café", model="m")       # NFC
    assert await emb.get_embedding("café", model="m") == vc  # NFD
    assert seen == ["hello", "café"]


@pytest.mark.asyncio
async def test_pre_fix_merged_entry_not_served(tmp_path, monkeypatch):
    cache, seen = _install(tmp_path, monkeypatch)
    # A vector cached under the old fingerprint key (possibly the merged
    # twin's) must not answer a post-fix lookup.
    await cache.set(f"{fingerprint('US')}|m", [9.0, 9.0, 9.0],
                    authoritative=True)
    v = await emb.get_embedding("US", model="m")
    assert seen == ["US"]
    assert v != [9.0, 9.0, 9.0]
