"""Ingest-atomicity _execute: sync driver BaseException mirror.

bounded_await converts BaseException raised inside the awaitable, but
evaluating graphiti.driver.execute_query(...) is synchronous
caller-side code. A hostile driver property / execute_query raising
KeyboardInterrupt/SystemExit/GeneratorExit/custom BaseException
escaped verbatim with its message (bolt URI credentials) and could
kill the process (probed 2026-12-17: 12/12 sync shapes leaked).
Outer cancellation and ConstraintError semantics must survive.
"""
import asyncio

import pytest
from neo4j.exceptions import ConstraintError

from core.ingest_atomicity import _execute

SECRET = "bolt://neo4j:SECRET@host"


class _Boom(BaseException):
    pass


def _graphiti(shape, exc):
    class _G:
        pass

    g = _G()
    if shape == "driver-prop":
        class _G2:
            @property
            def driver(self):
                raise exc

        return _G2()
    if shape == "execute-prop":
        class _D2:
            @property
            def execute_query(self):
                raise exc

        g.driver = _D2()
        return g

    class _Driver:
        def execute_query(self, query, **params):
            raise exc

    g.driver = _Driver()
    return g


@pytest.mark.parametrize("shape", ["driver-prop", "execute-prop", "sync-raise"])
@pytest.mark.parametrize(
    "exc_type", [KeyboardInterrupt, SystemExit, GeneratorExit, _Boom])
def test_sync_driver_baseexception_is_clean_runtime_error(shape, exc_type):
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_execute(_graphiti(shape, exc_type(SECRET)), "RETURN 1"))
    assert str(caught.value) == "graph query failed"
    assert SECRET not in str(caught.value)


def test_honest_exception_and_constraint_error_stay_clean():
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_execute(
            _graphiti("sync-raise", ValueError(SECRET)), "RETURN 1"))
    assert str(caught.value) == "graph query failed"
    with pytest.raises(ConstraintError) as caught:
        asyncio.run(_execute(
            _graphiti("sync-raise", ConstraintError(SECRET)), "RETURN 1"))
    assert SECRET not in str(caught.value)


def test_success_and_outer_cancellation_unchanged():
    class _OkDriver:
        async def execute_query(self, query, **params):
            class _Res:
                records = [{"n": 1}]

            return _Res()

    class _G:
        driver = _OkDriver()

    # _execute normalises the driver result (records hardening):
    # callers see a plain tuple of rows, never the raw driver object.
    assert asyncio.run(_execute(_G(), "RETURN 1")).records == ({"n": 1},)

    class _HangDriver:
        async def execute_query(self, query, **params):
            await asyncio.sleep(60)

    class _G2:
        driver = _HangDriver()

    async def _cancel():
        task = asyncio.ensure_future(_execute(_G2(), "RETURN 1"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel())
