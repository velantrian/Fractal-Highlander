"""Bootstrap scalar-attestation / error-leak / hang hardening.

Probes (2026-12-15): ensure_graphiti_ready attested True/1/"ready"/
b"ready"/["x"]/{"driver": 1} as the ready graph (only falsy values
were refused, via a truthiness check a hostile __bool__ could raise
through, leaking driver text); a raising ensure_ready property, sync
call, async body, or client factory leaked the raw error (bolt URI /
secret) to the caller; a hung ensure_ready hung the gate forever.
"""
import asyncio
from types import SimpleNamespace as NS

import pytest

from core import bootstrap

SECRET = "bolt://user:secret@host"


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


@pytest.mark.parametrize(
    "scalar",
    [True, 1, 1.5, "ready", b"ready", bytearray(b"x"), ["x"], ("x",),
     {"driver": 1}, {"x"}, frozenset({"x"}), None],
)
@pytest.mark.asyncio
async def test_bootstrap_truthy_scalar_is_not_a_ready_graph(monkeypatch, scalar):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(scalar)
    )
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_hostile_bool_never_consulted(monkeypatch):
    class _Graph:
        def __bool__(self):
            raise RuntimeError(SECRET)

    graph = _Graph()
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph


@pytest.mark.asyncio
async def test_bootstrap_errors_are_type_only(monkeypatch):
    class _RaisingProp:
        @property
        def ensure_ready(self):
            raise RuntimeError(SECRET)

    class _SyncRaise:
        def ensure_ready(self):
            raise RuntimeError(SECRET)

    class _AsyncRaise:
        async def ensure_ready(self):
            raise RuntimeError(SECRET)

    def _factory_raise():
        raise RuntimeError(SECRET)

    cases = [
        (lambda: _RaisingProp(), "unavailable"),
        (lambda: _SyncRaise(), "unavailable"),
        (lambda: _AsyncRaise(), "did not become ready"),
        (_factory_raise, "unavailable"),
        (lambda: None, "unavailable"),
        (lambda: "yes", "unavailable"),
    ]
    for factory, fragment in cases:
        monkeypatch.setattr(bootstrap, "get_graphiti_client", factory)
        with pytest.raises(RuntimeError) as excinfo:
            await bootstrap.ensure_graphiti_ready()
        assert SECRET not in str(excinfo.value)
        assert fragment in str(excinfo.value)


@pytest.mark.asyncio
async def test_bootstrap_hung_client_times_out_clean(monkeypatch):
    class _Hung:
        async def ensure_ready(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Hung())
    with pytest.raises(TimeoutError) as excinfo:
        await bootstrap.ensure_graphiti_ready()
    assert SECRET not in str(excinfo.value)


@pytest.mark.asyncio
async def test_bootstrap_cancellation_propagates(monkeypatch):
    class _Hung:
        async def ensure_ready(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Hung())
    task = asyncio.create_task(bootstrap.ensure_graphiti_ready())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_bootstrap_real_graph_object_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
