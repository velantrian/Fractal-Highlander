"""Bootstrap non-graph category / inner-timeout honesty hardening.

Probes (2026-12-15): ensure_graphiti_ready attested a nested coroutine,
Future, exception, class, module, function, memoryview, range, slice,
Decimal, UUID, Path, datetime and timedelta as the ready graph (the
denylist covered only scalars/plain containers); an inner TimeoutError
raised instantly was reported as this gate's own "did not become ready
in time", misattributing the cause.
"""
import asyncio
import datetime
import decimal
import pathlib
import types
import uuid
import warnings
from types import SimpleNamespace as NS

import pytest

from core import bootstrap


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


async def _never():
    await asyncio.sleep(60)


@pytest.mark.parametrize(
    "value",
    [ValueError("x"), int, types, len, memoryview(b"x"), range(3),
     slice(1), decimal.Decimal(1), uuid.uuid4(), pathlib.Path("/tmp"),
     datetime.datetime.now(), datetime.date.today(),
     datetime.timedelta(days=1)],
)
@pytest.mark.asyncio
async def test_bootstrap_nongraph_category_is_not_ready(monkeypatch, value):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(value)
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_nested_coroutine_rejected_and_closed(monkeypatch):
    coro = _never()
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(coro)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
    assert coro.cr_frame is None  # closed, not left un-awaited


@pytest.mark.asyncio
async def test_bootstrap_nested_future_is_not_ready(monkeypatch):
    future = asyncio.get_running_loop().create_future()
    future.set_result(object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(future)
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_inner_timeout_not_misattributed(monkeypatch):
    class _InnerTimeout:
        async def ensure_ready(self):
            raise TimeoutError("inner driver detail")

    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _InnerTimeout()
    )
    with pytest.raises(RuntimeError) as excinfo:
        await bootstrap.ensure_graphiti_ready()
    assert not isinstance(excinfo.value, TimeoutError)
    assert "in time" not in str(excinfo.value)
    assert "inner driver detail" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_bootstrap_gate_timeout_still_reported_in_time(monkeypatch):
    class _Hung:
        async def ensure_ready(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Hung())
    with pytest.raises(TimeoutError, match="in time"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_ordinary_graph_object_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
