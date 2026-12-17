"""BaseException source mirror in migrations (2026-12-17 probe).

Sync caller-code surfaces -- driver.execute_query evaluation,
graphiti.driver property, result.records property, record get(),
the migrations iterable, hostile __str__ on a driver Exception --
caught only Exception (or nothing), so forged KeyboardInterrupt/
SystemExit/custom BaseException escaped verbatim with its message.
bounded_await already converts BaseException inside the awaitable;
genuine outer cancellation must still propagate.
"""

import asyncio

import pytest

from core.migrations import Migration, applied_migrations, apply_migrations, ensure_migrations_table

SECRET = "SECRET-XYZ"


class _Evil(BaseException):
    pass


def _exceptions():
    return [KeyboardInterrupt(SECRET), SystemExit(SECRET), _Evil(SECRET)]


def _ids(exc):
    return type(exc).__name__


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_sync_driver_call_baseexception_clean(exc):
    class D:
        def execute_query(self, q, **kw):
            raise exc

    class G:
        driver = D()

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(ensure_migrations_table(G()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_driver_property_baseexception_clean(exc):
    class G:
        @property
        def driver(self):
            raise exc

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(ensure_migrations_table(G()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_records_property_baseexception_clean(exc):
    class R:
        @property
        def records(self):
            raise exc

    class D:
        async def execute_query(self, q, **kw):
            return R()

    class G:
        driver = D()

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(applied_migrations(G()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_record_get_baseexception_clean(exc):
    class Rec:
        def get(self, k):
            raise exc

    class R:
        records = [Rec()]

    class D:
        async def execute_query(self, q, **kw):
            return R()

    class G:
        driver = D()

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(applied_migrations(G()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_migrations_iterable_baseexception_clean(exc):
    def gen():
        yield Migration(migration_id="001.cypher", checksum="abc123",
                        statements=("RETURN 1",))
        raise exc

    with pytest.raises(TypeError) as caught:
        asyncio.run(apply_migrations(object(), migrations=gen()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=_ids)
def test_hostile_exc_str_baseexception_clean(exc):
    class BadStr(Exception):
        def __str__(self):
            raise exc

    class D:
        async def execute_query(self, q, **kw):
            raise BadStr("x")

    class G:
        driver = D()

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(ensure_migrations_table(G()))
    assert SECRET not in str(caught.value)


def test_honest_empty_ledger_unchanged():
    class R:
        records = []

    class D:
        async def execute_query(self, q, **kw):
            return R()

    class G:
        driver = D()

    assert asyncio.run(applied_migrations(G())) == {}


def test_genuine_outer_cancellation_propagates():
    class D:
        async def execute_query(self, q, **kw):
            await asyncio.sleep(60)

    class G:
        driver = D()

    async def run():
        task = asyncio.create_task(ensure_migrations_table(G()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
