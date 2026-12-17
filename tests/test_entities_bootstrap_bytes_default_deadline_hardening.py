"""2026-12-16 probe: bytes scalar fields bypassed twin cleaning;
default lists stayed mutable/shared; model_copy(update=) attested
unvalidated values. Bootstrap: sync/blocking-awaitable ensure_ready
hung past the bound; deadline/cancel suppression attested late;
rejected nested Task/Future kept running.
"""
import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import core.bootstrap as bootstrap
from core.custom_entities import L3Summary, ProjectEntity


def test_bytes_identity_refused():
    with pytest.raises(ValidationError):
        ProjectEntity(name="own\u200ber".encode())
    with pytest.raises(ValidationError):
        ProjectEntity(name=b" " * 1_000_000 + b"A")
    with pytest.raises(ValidationError):
        ProjectEntity(name="A", components=[b"real"])
    with pytest.raises(ValidationError):
        L3Summary(summary_text="s", group_id="pers\u200bonal".encode())
    assert ProjectEntity(name="own\u200ber").name == "owner"


def test_default_lists_frozen_and_unshared():
    p = ProjectEntity(name="Alpha")
    with pytest.raises(Exception):
        p.components.append("FORGED\u200bcomponent")
    a = ProjectEntity(name="A")
    b = a.model_copy()
    assert a.components is not b.components


def test_model_copy_update_revalidates():
    with pytest.raises(ValidationError):
        ProjectEntity(name="A").model_copy(update={"name": ""})
    with pytest.raises(ValidationError):
        ProjectEntity(name="A").model_copy(update={"priority": 99})
    assert ProjectEntity(name="A").model_copy(
        update={"name": "B"}).name == "B"


def _client(monkeypatch, ensure_ready, timeout=0.2):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client",
        lambda: SimpleNamespace(ensure_ready=ensure_ready))
    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", timeout)


def test_blocking_custom_awaitable_refused_without_awaiting(monkeypatch):
    awaited = []

    class BlockingAwaitable:
        def __await__(self):
            awaited.append(True)
            yield
            return object()

    def ensure_ready():
        return BlockingAwaitable()

    _client(monkeypatch, ensure_ready)
    with pytest.raises(RuntimeError):
        asyncio.run(bootstrap.ensure_graphiti_ready())
    assert awaited == []

    # Sync ensure_ready returning a real coroutine stays legal.
    graph = object()

    async def fake():
        return graph

    _client(monkeypatch, lambda: fake())
    assert asyncio.run(bootstrap.ensure_graphiti_ready()) is graph


def test_deadline_suppression_not_attested(monkeypatch):
    graph = object()

    async def ensure_ready():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await asyncio.sleep(0.3)
            return graph

    _client(monkeypatch, ensure_ready)
    with pytest.raises(TimeoutError):
        asyncio.run(bootstrap.ensure_graphiti_ready())


def test_outer_cancel_suppression_not_attested(monkeypatch):
    graph = object()

    async def ensure_ready():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return graph

    _client(monkeypatch, ensure_ready, timeout=30)

    async def run():
        task = asyncio.create_task(bootstrap.ensure_graphiti_ready())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_nested_task_cancelled_on_rejection(monkeypatch):
    holder = {}

    async def ensure_ready():
        holder["task"] = asyncio.create_task(asyncio.sleep(10))
        return holder["task"]

    _client(monkeypatch, ensure_ready, timeout=5)
    with pytest.raises(RuntimeError):
        asyncio.run(bootstrap.ensure_graphiti_ready())
    assert holder["task"].cancelled()


def test_honest_async_ready_still_attested(monkeypatch):
    graph = object()

    async def ensure_ready():
        return graph

    _client(monkeypatch, ensure_ready)
    assert asyncio.run(bootstrap.ensure_graphiti_ready()) is graph
