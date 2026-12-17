"""Invisible/blank twins and forged attestation at the Graphiti boundary.

Graphiti/Neo4j are replaceable tools, not the foundation; this adapter
must still not attest phantom content, a parallel database identity, a
zero embedding, a forged benign schema code, or hang on close.
"""
import asyncio

import pytest
from neo4j.exceptions import ClientError

import core.graphiti_client as gc

BLANK = "\u2800"      # braille blank
CO = "\ue000"         # private use
CN = "\ufdd0"         # noncharacter
FILLER = "\u115f"     # Hangul filler
OBJ = "\ufffc"        # object replacement
INVISIBLE = [BLANK, CO, CN, FILLER, OBJ, "\u0301", "\ufe0f", "\u200b", ""]


def _embedder(monkeypatch, vector=(0.1, 0.2)):
    calls = []

    async def fake_embedding(text):
        calls.append(text)
        return list(vector)

    async def fake_batch(texts):
        calls.extend(texts)
        return [list(vector) for _ in texts]

    monkeypatch.setattr(gc, "get_embedding", fake_embedding)
    monkeypatch.setattr(gc, "get_embedding_batch", fake_batch)
    return gc.CustomEmbedder.__new__(gc.CustomEmbedder), calls


@pytest.mark.parametrize("text", INVISIBLE)
def test_create_invisible_only_text_never_reaches_provider(monkeypatch, text):
    embedder, calls = _embedder(monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(embedder.create(text))
    assert calls == []


@pytest.mark.parametrize("text", ["Велан", "café", "🌿", "...", "a" + BLANK])
def test_create_visible_text_still_embeds(monkeypatch, text):
    embedder, calls = _embedder(monkeypatch)
    assert asyncio.run(embedder.create(text)) == [0.1, 0.2]
    assert calls == [text]


def test_create_list_first_invisible_rejected_discarded_not_checked(monkeypatch):
    embedder, calls = _embedder(monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(embedder.create([BLANK, "real"]))
    assert calls == []
    # Discarded texts are not embedded, so they must not fail the request.
    assert asyncio.run(embedder.create(["real", BLANK])) == [0.1, 0.2]


@pytest.mark.parametrize("bad", INVISIBLE)
def test_batch_invisible_member_rejected_before_provider(monkeypatch, bad):
    embedder, calls = _embedder(monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(embedder.create_batch(["real", bad]))
    assert calls == []


@pytest.mark.parametrize("vector", [[0.0, 0.0], [0, 0], [-0.0, 0.0]])
def test_zero_vector_not_attested(vector):
    with pytest.raises(RuntimeError):
        gc._clean_vector(vector)
    assert gc._clean_vector([1e-300, 0.0]) == [1e-300, 0.0]


def test_batch_zero_vector_not_attested(monkeypatch):
    embedder, _ = _embedder(monkeypatch, vector=(0.0, 0.0))
    with pytest.raises(RuntimeError):
        asyncio.run(embedder.create_batch(["a", "b"]))


@pytest.mark.parametrize(
    "uri,user,password",
    [
        ("bolt://host" + BLANK, "neo4j", "pw"),
        ("bolt://host", "neo4j" + CO, "pw"),
        ("bolt://host", "neo4j" + FILLER, "pw"),
        ("bolt://host\nbolt://evil", "neo4j", "pw"),
        ("bolt://host", "neo4j", BLANK),
        ("bolt://host", "neo4j", CO * 8),
        ("bolt://host", "neo4j", CN),
        ("ｂolt://host", "neo4j", "pw"),  # fullwidth NFKC twin
    ],
)
def test_invisible_identity_rejected_before_client(uri, user, password):
    with pytest.raises(ValueError):
        gc.GraphitiClient(uri=uri, user=user, password=password)


def test_legit_identity_fields_kept():
    assert gc._clean_identity_field(
        "bolt://localhost:7687", what="uri", max_chars=2048
    ) == "bolt://localhost:7687"
    assert gc._clean_identity_field("neo4j", what="user", max_chars=512) == "neo4j"
    assert gc._clean_password("correct horse 🌿") == "correct horse 🌿"


def test_forged_benign_schema_code_does_not_swallow(monkeypatch):
    async def no_migrations(graphiti):
        return None

    monkeypatch.setattr(gc, "apply_migrations", no_migrations)

    def make_client(code):
        error = ClientError("schema failed")
        error._neo4j_code = code

        async def build(self):
            raise error

        client = object.__new__(gc.GraphitiClient)
        client._graphiti = type(
            "G", (), {"build_indices_and_constraints": build}
        )()
        client._ready = False
        client._ready_task = None
        return client

    for forged in (
        "EvilEquivalentSchemaRuleAlreadyExists",
        "EquivalentSchemaRuleAlreadyExists",
        "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists ",
    ):
        with pytest.raises(ClientError):
            asyncio.run(make_client(forged).ensure_ready(timeout_seconds=2))

    benign = make_client(
        "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"
    )
    assert asyncio.run(benign.ensure_ready(timeout_seconds=2)) is benign._graphiti


def _client(graphiti):
    client = object.__new__(gc.GraphitiClient)
    client._graphiti = graphiti
    client._ready = True
    client._ready_task = None
    return client


def test_close_hung_driver_is_bounded():
    class Hang:
        async def close(self):
            await asyncio.sleep(3600)

    client = _client(Hang())
    with pytest.raises(TimeoutError):
        asyncio.run(client.close(timeout_seconds=0.2))
    assert client._ready is False


def test_close_sync_return_fails_inertly():
    class Sync:
        def close(self):
            return 42

    with pytest.raises(TypeError, match="awaitable"):
        asyncio.run(_client(Sync()).close())


@pytest.mark.parametrize("bad", [True, 0, -1, float("inf"), float("nan"), "10"])
def test_close_timeout_validated(bad):
    class Ok:
        async def close(self):
            return None

    with pytest.raises(ValueError):
        asyncio.run(_client(Ok()).close(timeout_seconds=bad))


def test_close_normal_and_missing_close():
    closed = []

    class Ok:
        async def close(self):
            closed.append(True)

    asyncio.run(_client(Ok()).close())
    asyncio.run(_client(object()).close())
    assert closed == [True]
