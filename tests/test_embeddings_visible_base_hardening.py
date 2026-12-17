"""Embeddings visible-base hardening (2026-12-15 cycle).

Blank glyphs (braille blank, Hangul fillers, object replacement),
private-use Co, unassigned/noncharacter Cn and Mc viramas passed
``_inert``: "text-emb" + U+2800 minted a parallel model partition
splitting the per-model dimension binding while rendering as the
honest model, and punctuation-only model/key attested a phantom.
Invisible-only text survived ``_normalise`` as non-empty and was
fingerprinted, sent to the provider and cached as phantom content.
"""
import asyncio

import pytest

from core import embeddings as e

BLANKS = [
    "\u2800", "\u115f", "\u1160", "\ufffc", "\u3164", "\uffa0",
    "\u034f", "\u17b4", "\u17b5", "\ue000", "\U000f0000",
    "\ufdd0", "\ufffe", "\ua9c0", "\ua953",
]


@pytest.mark.parametrize("blank", BLANKS)
def test_model_blank_twin_rejected(blank):
    with pytest.raises(ValueError):
        e._validate_model("text-emb" + blank)
    with pytest.raises(ValueError):
        e._validate_model("text" + blank + "emb")


@pytest.mark.parametrize("blank", BLANKS)
def test_cache_key_blank_twin_rejected(blank):
    with pytest.raises(ValueError):
        e._validate_key("abc123|text-emb" + blank)


@pytest.mark.parametrize("phantom", ["...", "---", "___", "|||", "///"])
def test_punctuation_only_model_and_key_rejected(phantom):
    with pytest.raises(ValueError):
        e._validate_model(phantom)
    with pytest.raises(ValueError):
        e._validate_key(phantom + "|" + phantom)


@pytest.mark.parametrize("blank", BLANKS)
def test_invisible_only_text_normalises_empty(blank):
    assert e._normalise(blank * 3) == ""


def test_combining_only_text_normalises_empty():
    assert e._normalise("\u0301\u0302") == ""


def test_invisible_only_embedding_never_reaches_provider(monkeypatch):
    called = []

    async def fake_fetch(texts, model):
        called.append(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(e, "_fetch_embeddings", fake_fetch)
    result = asyncio.run(e.get_embedding("\u2800\ue000\ufdd0"))
    assert result is None
    assert called == []


def test_legit_models_and_keys_still_pass():
    for model in ("text-embedding-3-small", "voyage-3", "BAAI/bge-m3",
                  "nomic-embed-text:v1.5", "модель-1"):
        assert e._validate_model(model) == model
    key = "a" * 64 + "|text-embedding-3-small"
    assert e._validate_key(key) == key


def test_visible_text_still_normalises():
    assert e._normalise("  привет мир  ") == "привет мир"
    assert e._normalise("...") == "..."
    assert e._normalise("\U0001f600") == "\U0001f600"
    assert e._normalise("cafe\u0301") == "cafe\u0301"
