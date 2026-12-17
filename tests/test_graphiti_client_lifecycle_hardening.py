"""Graphiti client lifecycle: bounded single-flight init, explicit DB switch,
replaced-client close, loop-local write semaphore, embedder list speed."""
import asyncio
import math

import pytest

from core import graphiti_client as gc


def _client(build):
    client = object.__new__(gc.GraphitiClient)
    client._graphiti = type("G", (), {"build_indices_and_constraints": build})()
    client._ready = False
    client._ready_task = None
    client._identity_digest = "x"
    return client


def test_ensure_ready_timeout_is_bounded_and_init_continues(monkeypatch):
    calls = []

    async def slow_build(self):
        calls.append(1)
        await asyncio.sleep(0.3)

    async def no_migrations(graphiti):
        return None

    monkeypatch.setattr(gc, "apply_migrations", no_migrations)
    client = _client(slow_build)

    async def run():
        with pytest.raises(TimeoutError):
            await client.ensure_ready(timeout_seconds=0.05)
        # The same attempt continues; joining it does not restart the build.
        graphiti = await client.ensure_ready(timeout_seconds=2)
        assert graphiti is client._graphiti
        assert calls == [1]
        # Ready path is immediate and does not rebuild.
        assert await client.ensure_ready(timeout_seconds=0.01) is graphiti
        assert calls == [1]

    asyncio.run(run())


def test_ensure_ready_concurrent_single_flight_and_waiter_cancel(monkeypatch):
    calls = []

    async def slow_build(self):
        calls.append(1)
        await asyncio.sleep(0.2)

    async def no_migrations(graphiti):
        return None

    monkeypatch.setattr(gc, "apply_migrations", no_migrations)
    client = _client(slow_build)

    async def run():
        first = asyncio.create_task(client.ensure_ready(timeout_seconds=2))
        second = asyncio.create_task(client.ensure_ready(timeout_seconds=2))
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # Cancelling one waiter must not cancel initialization for others.
        assert await second is client._graphiti
        assert calls == [1]

    asyncio.run(run())


def test_ensure_ready_failure_is_not_cached(monkeypatch):
    attempts = []

    async def flaky_build(self):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("db down")

    async def no_migrations(graphiti):
        return None

    monkeypatch.setattr(gc, "apply_migrations", no_migrations)
    client = _client(flaky_build)

    async def run():
        with pytest.raises(RuntimeError, match="db down"):
            await client.ensure_ready(timeout_seconds=2)
        assert await client.ensure_ready(timeout_seconds=2) is client._graphiti
        assert len(attempts) == 2

    asyncio.run(run())


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf, True, "5", 3601])
def test_ensure_ready_rejects_unbounded_timeout(bad):
    client = _client(lambda self: None)
    with pytest.raises(ValueError):
        asyncio.run(client.ensure_ready(timeout_seconds=bad))


class _FakeClient:
    created = []

    def __init__(self, uri, user, password):
        self.uri = uri
        self._identity_digest = gc._identity_digest(
            uri, user, password, *gc._llm_identity_fields())
        self.closed = False
        _FakeClient.created.append(self)

    async def close(self):
        self.closed = True


def test_singleton_refuses_silent_database_switch_and_closes_replaced(monkeypatch):
    _FakeClient.created = []
    monkeypatch.setattr(gc, "GraphitiClient", _FakeClient)
    monkeypatch.setattr(gc, "_graphiti_singleton", None)
    monkeypatch.setenv("NEO4J_URI", "bolt://a:7687")
    monkeypatch.setenv("NEO4J_USER", "u1")
    monkeypatch.setenv("NEO4J_PASSWORD", "p1")
    first = gc.get_graphiti_client()
    assert gc.get_graphiti_client() is first

    monkeypatch.setenv("NEO4J_URI", "bolt://b:7687")
    with pytest.raises(RuntimeError, match="force_new"):
        gc.get_graphiti_client()
    # The refused switch neither replaced nor closed the live client.
    assert gc._graphiti_singleton is first
    assert first.closed is False

    second = gc.get_graphiti_client(force_new=True)
    assert second is not first and second.uri == "bolt://b:7687"
    assert first.closed is True  # replaced driver pool is not leaked

    gc.reset_graphiti_client()
    assert second.closed is True
    assert gc._graphiti_singleton is None


def test_embedder_create_list_embeds_only_returned_text(monkeypatch):
    seen = []

    async def fake_embedding(text):
        seen.append(text)
        return [0.5, 0.25]

    async def forbidden_batch(texts):  # pragma: no cover - must not be called
        raise AssertionError("create(list) must not embed discarded texts")

    monkeypatch.setattr(gc, "get_embedding", fake_embedding)
    monkeypatch.setattr(gc, "get_embedding_batch", forbidden_batch)
    embedder = gc.CustomEmbedder()
    assert asyncio.run(embedder.create(["first"] + ["x"] * 49)) == [0.5, 0.25]
    assert seen == ["first"]
    with pytest.raises(TypeError):
        asyncio.run(embedder.create(["ok", 123]))
    with pytest.raises(ValueError):
        asyncio.run(embedder.create([]))


def test_write_semaphore_is_per_loop_not_per_reused_id():
    async def grab():
        return gc.get_write_semaphore()

    first = asyncio.run(grab())
    second = asyncio.run(grab())
    # A new loop gets its own semaphore even if it reuses the closed
    # loop's id; within one loop the semaphore is stable.
    assert first is not second

    async def twice():
        return gc.get_write_semaphore() is gc.get_write_semaphore()

    assert asyncio.run(twice()) is True
