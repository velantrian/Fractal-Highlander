"""Bootstrap BaseException mirror + cancellation snapshot (2026-12-17).

Probe (HOLES=9, CONTROLS=5): factory/descriptor/sync and async
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with the secret-bearing message; async KeyboardInterrupt killed the
process (asyncio re-raises it out of the task step), SystemExit
exited it. A rejected exact Task whose body raised BaseException on
cancel leaked the same way. Conversion now happens inside the gate's
own exact Task, sync surfaces fail closed type-only, and only a
cancellation requested during the call (snapshot, not cancelling()>0)
counts as outer -- a survived earlier cancellation must not let a
self-cancelling client forge it or reject an honest graph.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core import bootstrap

SECRET = "SECRET-BOOTSTRAP-BASEEXCEPTION"


class Boom(BaseException):
    pass


def _async_client(exc):
    class Client:
        async def ensure_ready(self):
            raise exc
    return Client()


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET), Boom(SECRET)])
async def test_factory_baseexception_sanitised(monkeypatch, exc):
    def factory():
        raise exc
    monkeypatch.setattr(bootstrap, "get_graphiti_client", factory)
    with pytest.raises(RuntimeError, match="unavailable") as info:
        await bootstrap.ensure_graphiti_ready()
    assert SECRET not in str(info.value)


@pytest.mark.asyncio
async def test_descriptor_and_sync_baseexception_sanitised(monkeypatch):
    class Descriptor:
        @property
        def ensure_ready(self):
            raise Boom(SECRET)

    class Sync:
        def ensure_ready(self):
            raise Boom(SECRET)

    for client in (Descriptor(), Sync()):
        monkeypatch.setattr(
            bootstrap, "get_graphiti_client", lambda c=client: c)
        with pytest.raises(RuntimeError, match="unavailable") as info:
            await bootstrap.ensure_graphiti_ready()
        assert SECRET not in str(info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET), Boom(SECRET),
                                 GeneratorExit(SECRET)])
async def test_async_baseexception_converted_not_fatal(monkeypatch, exc):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _async_client(exc))
    with pytest.raises(RuntimeError, match="did not become ready") as info:
        await bootstrap.ensure_graphiti_ready()
    assert SECRET not in str(info.value)


@pytest.mark.asyncio
async def test_rejected_task_cleanup_baseexception_sanitised(monkeypatch):
    class Client:
        async def ensure_ready(self):
            async def body():
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    raise Boom(SECRET)
            return asyncio.Task(body())

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: Client())
    with pytest.raises(RuntimeError, match="did not become ready") as info:
        await bootstrap.ensure_graphiti_ready()
    assert SECRET not in str(info.value)


@pytest.mark.asyncio
async def test_rejected_asyncgen_cleanup_baseexception_sanitised(monkeypatch):
    async def agen():
        try:
            yield 1
        finally:
            raise Boom(SECRET)

    gen = agen()
    await gen.__anext__()  # started: finally really runs on aclose

    class Client:
        async def ensure_ready(self):
            return gen

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: Client())
    with pytest.raises(RuntimeError, match="did not become ready") as info:
        await bootstrap.ensure_graphiti_ready()
    assert SECRET not in str(info.value)


async def _survived_cancellation(monkeypatch, client):
    """Run the gate in a task that already survived one cancellation."""
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: client)
    outcome = {}

    async def wrapper():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            pass  # survived: cancelling() now reads 1 forever
        try:
            outcome["result"] = await bootstrap.ensure_graphiti_ready()
        except BaseException as exc:  # noqa: BLE001 - verdict capture
            outcome["error"] = exc

    task = asyncio.create_task(wrapper())
    await asyncio.sleep(0.02)
    task.cancel()
    await asyncio.wait_for(task, timeout=5)
    return outcome


@pytest.mark.asyncio
async def test_survived_cancellation_honest_graph_passes(monkeypatch):
    graph = SimpleNamespace(driver=object())

    class Client:
        async def ensure_ready(self):
            return graph

    outcome = await _survived_cancellation(monkeypatch, Client())
    assert outcome.get("result") is graph, outcome


@pytest.mark.asyncio
async def test_survived_cancellation_self_cancel_not_forged(monkeypatch):
    outcome = await _survived_cancellation(
        monkeypatch, _async_client(asyncio.CancelledError(SECRET)))
    error = outcome.get("error")
    assert type(error) is RuntimeError, outcome
    assert SECRET not in str(error)


@pytest.mark.asyncio
async def test_outer_cancellation_still_propagates(monkeypatch):
    class Client:
        async def ensure_ready(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: Client())
    task = asyncio.create_task(bootstrap.ensure_graphiti_ready())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
