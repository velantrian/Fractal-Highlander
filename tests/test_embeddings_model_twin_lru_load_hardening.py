"""Embeddings model-twin + LRU-load hardening (2026-12-16 cycle).

``_inert`` refused invisible glyphs but not visible twins: a Cyrillic
``е`` in "tеxt-embedding", a fraction slash, lenticular brackets or a
box/block separator each minted a parallel model partition splitting
the per-model dimension binding while rendering as the honest model,
and a "|" inside the model name collapsed the dim partition onto the
suffix after the last pipe ("provider|text-emb" bound as "text-emb").
Separately, loading a cache file larger than a shrunk ``max_size``
kept the OLDEST entries and dropped the newest: the snapshot is
written oldest->newest (LRU order) and the loader broke at the cap.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from core import embeddings as e



def _fresh() -> str:
    """An hour ago: a fixed date outlived the 168 h TTL on 2026-12-23."""
    return (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()


TWIN_MODELS = [
    "t\u0435xt-embedding-3-small",   # Cyrillic e
    "text-embedding-3-sm\u0430ll",   # Cyrillic a
    "text\u2044embedding",           # fraction slash
    "text\u2215embedding",           # division slash
    "text\u3010embedding\u3011",     # lenticular brackets
    "text\u2500embedding",           # box drawing horizontal
    "text\u2591embedding",           # block shade
    "text\u23b4embedding",           # bracket piece
    "m\u0578del",                    # Armenian o look-alike
    "\u1d1bext-emb",                 # small capital T
    "provider|text-emb",             # pipe collapses dim partition
    "text-emb|other",
    "text[emb]",
]

HONEST_MODELS = [
    "text-embedding-3-small",
    "org/model-v2",
    "model:v2",
    "model@v2",
    "\u0442\u0435\u043a\u0441\u0442-\u043c\u043e\u0434\u0435\u043b\u044c",
    "modell-\u00fc",
]


@pytest.mark.parametrize("model", TWIN_MODELS)
def test_twin_model_rejected(model):
    with pytest.raises(ValueError):
        e._validate_model(model)


@pytest.mark.parametrize("model", HONEST_MODELS)
def test_honest_model_stays_legal(model):
    assert e._validate_model(model) == model


@pytest.mark.parametrize("key", [
    "abc123|t\u0435xt-emb",
    "abc123|text\u2500emb",
    "abc123|text\u2044emb",
    "abc123|a|b",
])
def test_twin_cache_key_rejected(key):
    with pytest.raises(ValueError):
        e._validate_key(key)


@pytest.mark.parametrize("key", [
    "abc123|text-embedding-3-small",
    "abc123|\u0442\u0435\u043a\u0441\u0442-\u043c\u043e\u0434\u0435\u043b\u044c",
    "abc123|org/model-v2",
])
def test_honest_cache_key_stays_legal(key):
    assert e._validate_key(key) == key


def test_load_keeps_newest_when_cap_shrunk(tmp_path):
    path = tmp_path / "c.json"
    data = {
        f"k{i}|m": {
            "embedding": [float(i + 1), 1.0],
            "created_at": _fresh(),
        }
        for i in range(5)
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    cache = e.EmbeddingCache(max_size=3, ttl_hours=168, cache_file=path)
    asyncio.run(cache._ensure_loaded())
    assert list(cache._cache.keys()) == ["k2|m", "k3|m", "k4|m"]


def test_load_expired_do_not_crowd_out_newest(tmp_path):
    path = tmp_path / "c.json"
    data = {
        f"k{i}|m": {
            "embedding": [float(i + 1), 1.0],
            "created_at": "2020-01-01T00:00:00+00:00",
        }
        for i in range(3)
    }
    data.update({
        f"n{i}|m": {
            "embedding": [float(i + 1), 1.0],
            "created_at": _fresh(),
        }
        for i in range(3)
    })
    path.write_text(json.dumps(data), encoding="utf-8")
    cache = e.EmbeddingCache(max_size=3, ttl_hours=168, cache_file=path)
    asyncio.run(cache._ensure_loaded())
    assert list(cache._cache.keys()) == ["n0|m", "n1|m", "n2|m"]
