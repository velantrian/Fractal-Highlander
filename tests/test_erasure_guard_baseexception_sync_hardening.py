"""core/erasure_guard sync BaseException mirror.

2026-12-17 probe HOLES=18: _execute evaluated
graphiti.driver.execute_query(...) inside the await's try, so a hostile
driver/execute_query property or sync raise escaped verbatim --
KeyboardInterrupt/SystemExit/custom BaseException with the bolt secret,
sync CancelledError masquerading as outer cancellation, sync
TimeoutError as budget expiry (bounded_await only converts what the
awaitable raises). Hostile error ``code`` property, result ``records``
property and row ``get`` leaked the same way. Now the sync surface is
evaluated separately and every caller-facing read fails closed clean;
genuine outer cancellation and the plain driver code still pass.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core import erasure_guard as eg

SECRET = "bolt://neo4j:hunter2secret@host"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
        asyncio.CancelledError(SECRET), TimeoutError(SECRET)]


def _driver_prop(exc):
    class G:
        @property
        def driver(self):
            raise exc
    return G()


def _exec_prop(exc):
    class D:
        @property
        def execute_query(self):
            raise exc
    return SimpleNamespace(driver=D())


def _sync_raise(exc):
    class D:
        def execute_query(self, query, **params):
            raise exc
    return SimpleNamespace(driver=D())


def _async_raise(exc):
    class D:
        async def execute_query(self, query, **params):
            raise exc
    return SimpleNamespace(driver=D())


def _result(result):
    class D:
        async def execute_query(self, query, **params):
            return result
    return SimpleNamespace(driver=D())


@pytest.mark.parametrize("make", [_driver_prop, _exec_prop, _sync_raise])
@pytest.mark.parametrize("exc", EXCS)
def test_sync_driver_surface_fails_clean(make, exc):
    with pytest.raises(RuntimeError, match="erasure driver query failed") as ei:
        asyncio.run(eg._execute(make(exc), "RETURN 1"))
    assert SECRET not in str(ei.value)


def test_hostile_code_property_fails_clean():
    class CodeBoom(Exception):
        @property
        def code(self):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(RuntimeError, match="erasure driver query failed") as ei:
        asyncio.run(eg._execute(_async_raise(CodeBoom("x")), "RETURN 1"))
    assert SECRET not in str(ei.value)
    assert getattr(ei.value, "code", None) is None


def test_plain_code_still_carried_message_never():
    class CodeOk(Exception):
        code = "Neo.ClientError.Schema.ConstraintAlreadyExists"
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(eg._execute(_async_raise(CodeOk(SECRET)), "RETURN 1"))
    assert ei.value.code == CodeOk.code
    assert SECRET not in str(ei.value)


def test_hostile_records_property_refuses_clean():
    class RecBoom:
        @property
        def records(self):
            raise SystemExit(SECRET)
    with pytest.raises(RuntimeError, match="unavailable or ambiguous") as ei:
        asyncio.run(eg.read_erasure_state(_result(RecBoom())))
    assert SECRET not in str(ei.value)
    with pytest.raises(RuntimeError, match="unavailable or ambiguous"):
        asyncio.run(eg.last_erasure_at(_result(RecBoom())))


def test_hostile_row_get_refuses_clean():
    class RowBoom:
        def get(self, key):
            raise Boom(SECRET)

    class RowGetProp:
        @property
        def get(self):
            raise KeyboardInterrupt(SECRET)
    for row in (RowBoom(), RowGetProp()):
        with pytest.raises(RuntimeError, match="invalid observation row") as ei:
            asyncio.run(eg.read_erasure_state(
                _result(SimpleNamespace(records=[row]))))
        assert SECRET not in str(ei.value)


def test_genuine_outer_cancellation_preserved():
    class D:
        async def execute_query(self, query, **params):
            await asyncio.sleep(60)
    async def run():
        task = asyncio.create_task(
            eg._execute(SimpleNamespace(driver=D()), "RETURN 1"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())


def test_honest_state_unchanged():
    result = SimpleNamespace(records=[{"revision": 3, "open": True}])
    assert asyncio.run(eg.read_erasure_state(_result(result))) == (3, True)
