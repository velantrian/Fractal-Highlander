"""Graphiti client subclass/twin forgery: invented vectors, shifted batch,
identity-digest boundary collision, lying timeout/ready, hostile close.

Neo4j is an optional external path (Велан 2026-12-15); these are local
contract tests with fakes, no database.
"""
import asyncio

import pytest
from neo4j.exceptions import ClientError

from core import graphiti_client as gc


def test_clean_vector_rejects_invented_and_overflowing_values():
    class EvilList(list):
        def __iter__(self):
            return iter([1.0, 2.0])

        def __len__(self):
            return 2

    class LyingFloat(float):
        def __float__(self):
            return 999.0

    with pytest.raises(RuntimeError):
        gc._clean_vector(EvilList([float("nan")]))
    with pytest.raises(RuntimeError):
        gc._clean_vector([LyingFloat(1.0)])
    with pytest.raises(RuntimeError):
        gc._clean_vector([10**10000])
    assert gc._clean_vector([1, 2.5]) == [1.0, 2.5]


def test_embedder_rejects_subclass_input_that_bypasses_caps(monkeypatch):
    seen = []

    async def fake_embedding(text):
        seen.append(text)
        return [1.0]

    monkeypatch.setattr(gc, "get_embedding", fake_embedding)

    class EvilStr(str):
        def __len__(self):
            return 1

    class EvilList(list):
        def __iter__(self):
            return iter(["good"])

        def __len__(self):
            return 1

    embedder = gc.CustomEmbedder()
    with pytest.raises(TypeError):
        asyncio.run(embedder.create(EvilStr("x" * 100_000)))
    with pytest.raises(TypeError):
        asyncio.run(embedder.create(EvilList([123])))
    assert seen == []
    assert asyncio.run(embedder.create("honest")) == [1.0]


def test_embedder_batch_lying_length_cannot_shift_vectors(monkeypatch):
    async def fake_batch(texts):
        class LyingVectors(list):
            def __len__(self):
                return len(texts)

        return LyingVectors([[1.0]])

    monkeypatch.setattr(gc, "get_embedding_batch", fake_batch)
    with pytest.raises(RuntimeError):
        asyncio.run(gc.CustomEmbedder().create_batch(["a", "b"]))


def test_identity_digest_has_no_field_boundary_collision():
    assert gc._identity_digest("a\0b", "c", "p") != gc._identity_digest(
        "a", "b\0c", "p"
    )
    assert gc._identity_digest("a", "b", "c\0d") != gc._identity_digest(
        "a", "b\0c", "d"
    )
    with pytest.raises(TypeError):
        gc._identity_digest("a", "b", b"p")  # type: ignore[arg-type]


def test_ensure_ready_truthy_flag_and_lying_timeout_do_not_attest():
    client = object.__new__(gc.GraphitiClient)
    client._graphiti = "UNINITIALIZED"
    client._ready = "yes"
    client._ready_task = None

    class LyingTimeout(float):
        def __float__(self):
            return 1.0

    with pytest.raises(ValueError):
        asyncio.run(client.ensure_ready(timeout_seconds=LyingTimeout(1.0)))


def test_schema_error_swallowed_only_by_driver_code(monkeypatch):
    async def no_migrations(graphiti):
        return None

    monkeypatch.setattr(gc, "apply_migrations", no_migrations)

    def make_client(error):
        async def build(self):
            raise error

        client = object.__new__(gc.GraphitiClient)
        client._graphiti = type(
            "G", (), {"build_indices_and_constraints": build}
        )()
        client._ready = False
        client._ready_task = None
        return client

    quoted = ClientError(
        "different failure quoting EquivalentSchemaRuleAlreadyExists"
    )
    with pytest.raises(ClientError):
        asyncio.run(make_client(quoted).ensure_ready(timeout_seconds=2))

    benign = ClientError("already exists")
    benign._neo4j_code = (  # driver-set field; public setter is deprecated
        "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"
    )
    client = make_client(benign)
    assert asyncio.run(client.ensure_ready(timeout_seconds=2)) is client._graphiti


def test_best_effort_close_never_blocks_replacement():
    class RaisingProperty:
        @property
        def close(self):
            raise RuntimeError("boom")

    class NonAwaitable:
        def close(self):
            return 42

    gc._close_client_best_effort(RaisingProperty())
    gc._close_client_best_effort(NonAwaitable())

    async def run():
        gc._close_client_best_effort(NonAwaitable())
        gc._close_client_best_effort(RaisingProperty())

    asyncio.run(run())


def test_write_semaphore_forged_limit_falls_back_to_serial(monkeypatch):
    class App:
        write_semaphore_limit = 10**9

    class Config:
        app = App()

    monkeypatch.setattr(gc, "get_config", lambda: Config())
    gc._write_semaphores.clear()

    async def run():
        semaphore = gc.get_write_semaphore()
        assert semaphore._value == 1

    asyncio.run(run())
    gc._write_semaphores.clear()
