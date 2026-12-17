"""Authorship sync driver surfaces: BaseException mirror closed.

Probed 2026-12-17 (HOLES=9/9): bounded_await converts driver
KeyboardInterrupt/SystemExit/custom BaseException inside the awaited
call, but the sync surfaces evaluated before it ever saw a coroutine
-- get_graphiti_client(), ensure_ready(), graphiti.driver,
execute_query() itself -- escaped verbatim with the secret-bearing
message, bypassing every caller's ``except Exception``. The result
stage had the same gap (records property, Record.data(), hostile
sys.modules["neo4j._data"] getattr). A sync TimeoutError from
execute_query also masqueraded as budget expiry: "whether the
AUTHORED edge committed is unknown" though no query was attempted.
Genuine outer cancellation must still propagate.
"""
import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship

SECRET = "bolt://user:SECRET@host"


class Boom(BaseException):
    pass


def _run(monkeypatch, client_factory):
    monkeypatch.setattr(authorship, "get_graphiti_client", client_factory)
    return asyncio.run(authorship.attach_author("e1", "owner"))


def _client(driver):
    return SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver)))


@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET),
                                 SystemExit(SECRET), Boom(SECRET),
                                 asyncio.CancelledError(SECRET)])
def test_get_client_baseexception_sanitised(monkeypatch, exc):
    def raiser():
        raise exc
    with pytest.raises(RuntimeError, match="driver query failed") as info:
        _run(monkeypatch, raiser)
    assert SECRET not in str(info.value)


def test_ensure_ready_sync_baseexception_sanitised(monkeypatch):
    def ensure_ready():
        raise Boom(SECRET)
    client = SimpleNamespace(ensure_ready=ensure_ready)
    with pytest.raises(RuntimeError, match="driver query failed") as info:
        _run(monkeypatch, lambda: client)
    assert SECRET not in str(info.value)


def test_driver_attr_baseexception_sanitised(monkeypatch):
    class Graphiti:
        @property
        def driver(self):
            raise Boom(SECRET)
    client = SimpleNamespace(ensure_ready=AsyncMock(return_value=Graphiti()))
    with pytest.raises(RuntimeError, match="driver query failed") as info:
        _run(monkeypatch, lambda: client)
    assert SECRET not in str(info.value)


def test_execute_query_sync_baseexception_sanitised(monkeypatch):
    def execute_query(*args, **kwargs):
        raise Boom(SECRET)
    driver = SimpleNamespace(execute_query=execute_query)
    with pytest.raises(RuntimeError, match="driver query failed") as info:
        _run(monkeypatch, lambda: _client(driver))
    assert SECRET not in str(info.value)


def test_execute_query_sync_timeout_not_budget_expiry(monkeypatch):
    # No coroutine was ever returned, so no query was attempted:
    # this must not read as the honest-unknown commit case.
    def execute_query(*args, **kwargs):
        raise TimeoutError(SECRET)
    driver = SimpleNamespace(execute_query=execute_query)
    with pytest.raises(RuntimeError, match="TimeoutError") as info:
        _run(monkeypatch, lambda: _client(driver))
    assert SECRET not in str(info.value)


def test_records_property_baseexception_malformed(monkeypatch):
    class Result:
        @property
        def records(self):
            raise Boom(SECRET)
    driver = SimpleNamespace(execute_query=AsyncMock(return_value=Result()))
    with pytest.raises(RuntimeError, match="malformed attestation") as info:
        _run(monkeypatch, lambda: _client(driver))
    assert SECRET not in str(info.value)


def test_record_data_baseexception_malformed(monkeypatch):
    fake = types.ModuleType("neo4j._data")

    class Record:
        def data(self):
            raise Boom(SECRET)

    fake.Record = Record
    monkeypatch.setitem(sys.modules, "neo4j._data", fake)
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=[Record()])))
    with pytest.raises(RuntimeError, match="malformed attestation") as info:
        _run(monkeypatch, lambda: _client(driver))
    assert SECRET not in str(info.value)


def test_hostile_module_getattr_malformed(monkeypatch):
    class EvilMod:
        def __getattr__(self, name):
            raise Boom(SECRET)

    monkeypatch.setitem(sys.modules, "neo4j._data", EvilMod())
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=[object()])))
    with pytest.raises(RuntimeError, match="malformed attestation") as info:
        _run(monkeypatch, lambda: _client(driver))
    assert SECRET not in str(info.value)


def test_honest_attach_still_attests(monkeypatch):
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=[{"uuid": "e1"}])))
    _run(monkeypatch, lambda: _client(driver))


def test_outer_cancellation_still_propagates(monkeypatch):
    async def hang(*args, **kwargs):
        await asyncio.sleep(60)

    driver = SimpleNamespace(execute_query=hang)
    monkeypatch.setattr(
        authorship, "get_graphiti_client", lambda: _client(driver))

    async def main():
        task = asyncio.create_task(authorship.attach_author("e1", "owner"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
