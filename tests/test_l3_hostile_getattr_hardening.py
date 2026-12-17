"""layers/l3_fractal hostile attribute reads must fail closed, not leak.

Probed 2026-12-17 (HOLES=11/11): _execute resolved
graphiti.driver.execute_query and called it synchronously before
bounded_await, and _exact_records read getattr(module, "Record") on
whatever sys.modules held. A hostile property raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with its secret. _safe_getattr treats a raising attribute as absent
(driver unavailable / row malformed), and a synchronous raise from
execute_query itself becomes a plain RuntimeError. Honest paths
unchanged. Sync reads, no await point: no genuine cancellation is
swallowed.
"""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from layers.l3_fractal import _exact_records, _execute

SECRET = "SECRET-L3-GETATTR-7f3a"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError]


@pytest.mark.parametrize("exc_type", EXCS)
def test_hostile_driver_property_fails_closed(exc_type):
    class Hostile:
        @property
        def driver(self):
            raise exc_type(SECRET)

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_execute(Hostile(), "RETURN 1"))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc_type", EXCS)
def test_hostile_execute_query_property_fails_closed(exc_type):
    class Driver:
        @property
        def execute_query(self):
            raise exc_type(SECRET)

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_execute(SimpleNamespace(driver=Driver()), "RETURN 1"))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc_type", EXCS)
def test_sync_raising_execute_query_fails_closed(exc_type):
    def execute_query(query, **kwargs):
        raise exc_type(SECRET)

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_execute(graphiti, "RETURN 1"))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc_type", EXCS[:3])
def test_hostile_module_record_read_fails_closed(exc_type, monkeypatch):
    class FakeModule:
        def __getattr__(self, name):
            raise exc_type(SECRET)

    monkeypatch.setitem(sys.modules, "neo4j._data", FakeModule())
    with pytest.raises(RuntimeError) as caught:
        _exact_records(SimpleNamespace(records=[object()]))
    assert SECRET not in str(caught.value)


def test_missing_driver_fails_closed():
    with pytest.raises(RuntimeError):
        asyncio.run(_execute(SimpleNamespace(), "RETURN 1"))
    with pytest.raises(RuntimeError):
        asyncio.run(_execute(SimpleNamespace(driver=None), "RETURN 1"))
    with pytest.raises(RuntimeError):
        asyncio.run(_execute(
            SimpleNamespace(driver=SimpleNamespace(execute_query=42)),
            "RETURN 1"))


def test_honest_driver_unchanged():
    async def execute_query(query, **kwargs):
        return SimpleNamespace(records=[{"uuid": "u1"}])

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))
    result = asyncio.run(_execute(graphiti, "RETURN 1"))
    assert _exact_records(result) == [{"uuid": "u1"}]
