"""core/erasure_scope sync BaseException mirror (erasure_guard twin).

2026-12-17 probe HOLES=18: _execute evaluated
graphiti.driver.execute_query(...) inside the await's try, so a hostile
driver/execute_query property or sync raise escaped verbatim --
KeyboardInterrupt/SystemExit/custom BaseException with the bolt secret,
sync CancelledError masquerading as outer cancellation, sync
TimeoutError as budget expiry (bounded_await only converts what the
awaitable raises). Hostile driver-error __str__, result records
property/iterable/generator and row mapping keys() leaked the same
way. Now the sync surface is evaluated separately and _rows fails
closed clean; honest rows and the redacted driver detail still pass.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core import erasure_scope as es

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
        def execute_query(self, q, **p):
            raise exc
    return SimpleNamespace(driver=D())


def _async_raise(exc):
    class D:
        async def execute_query(self, q, **p):
            raise exc
    return SimpleNamespace(driver=D())


def _result(result):
    class D:
        async def execute_query(self, q, **p):
            return result
    return SimpleNamespace(driver=D())


@pytest.mark.parametrize("mk", [_driver_prop, _exec_prop, _sync_raise])
@pytest.mark.parametrize("exc", EXCS)
def test_sync_driver_surface_fails_clean(mk, exc):
    with pytest.raises(RuntimeError, match="erasure driver query failed") as ei:
        asyncio.run(es._rows(mk(exc), "RETURN 1"))
    assert SECRET not in str(ei.value) and "hunter2secret" not in str(ei.value)
    assert "timed out" not in str(ei.value)  # sync TimeoutError != budget


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, Boom])
def test_hostile_driver_error_str_fails_clean(exc_type):
    class StrBoom(Exception):
        def __str__(self):
            raise exc_type(SECRET)
    with pytest.raises(RuntimeError, match="erasure driver query failed") as ei:
        asyncio.run(es._rows(_async_raise(StrBoom()), "RETURN 1"))
    assert SECRET not in str(ei.value)


def test_hostile_records_property_fails_clean():
    class RecBoom:
        @property
        def records(self):
            raise SystemExit(SECRET)
    with pytest.raises(ValueError, match="driver result without records"):
        asyncio.run(es._rows(_result(RecBoom()), "RETURN 1"))


@pytest.mark.parametrize("records", [
    type("IterBoom", (), {"__iter__": lambda self: (_ for _ in ()).throw(Boom(SECRET))})(),
])
def test_hostile_records_iterable_fails_clean(records):
    with pytest.raises(ValueError, match="driver result without records"):
        asyncio.run(es._rows(_result(SimpleNamespace(records=records)), "RETURN 1"))


def test_hostile_records_generator_fails_clean():
    class GenBoom:
        def __iter__(self):
            yield {"a": 1}
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(ValueError, match="driver result without records"):
        asyncio.run(es._rows(_result(SimpleNamespace(records=GenBoom())), "RETURN 1"))


@pytest.mark.parametrize("exc", [SystemExit(SECRET), ValueError(SECRET)])
def test_hostile_row_mapping_fails_clean(exc):
    class MapBoom:
        def keys(self):
            raise exc

        def __getitem__(self, k):
            return 1
    with pytest.raises(ValueError, match="driver result without records") as ei:
        asyncio.run(es._rows(_result(SimpleNamespace(records=[MapBoom()])), "RETURN 1"))
    assert SECRET not in str(ei.value)


def test_honest_rows_and_dict_subclass_stored_items():
    class DictBoom(dict):
        def keys(self):
            raise Boom(SECRET)
    rows = asyncio.run(es._rows(
        _result(SimpleNamespace(records=[{"a": 1}, DictBoom(b=2)])), "RETURN 1"))
    assert rows == [{"a": 1}, {"b": 2}]


def test_honest_driver_error_still_redacted_detail():
    with pytest.raises(RuntimeError, match="erasure driver query failed") as ei:
        asyncio.run(es._rows(_async_raise(RuntimeError("boom " + SECRET)), "RETURN 1"))
    assert "hunter2secret" not in str(ei.value)
    assert "boom" in str(ei.value)
