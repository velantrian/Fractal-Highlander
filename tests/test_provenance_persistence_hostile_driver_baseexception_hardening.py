"""Provenance persistence: hostile synchronous driver / records property.

Probed 2026-12-17: bounded_await converts BaseException raised inside
the awaitable, but evaluating graphiti.driver.execute_query(...) is
synchronous, so a hostile .driver property or execute_query raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with its message (bolt URI credentials). A hostile result.records
property did the same on all three read sites. HOLES=7/8 before the
fix; honest updated/unchanged/already_present and genuine outer
cancellation must keep working.
"""
import asyncio

import pytest

from core.provenance_persistence import persist_provenance_metadata

SECRET = "bolt://user:SECRET@host"
META = {"provenance_agent": "agent-x"}


class _Boom(BaseException):
    pass


class _SyncRaiseDriver:
    def __init__(self, exc):
        self._exc = exc

    def execute_query(self, query, **params):
        raise self._exc


class _Graphiti:
    def __init__(self, driver):
        self.driver = driver


class _HostileDriverProperty:
    @property
    def driver(self):
        raise _Boom(SECRET)


class _HostileRecords:
    def __init__(self, exc):
        self._exc = exc

    @property
    def records(self):
        raise self._exc


class _SeqDriver:
    def __init__(self, results):
        self._results = list(results)

    def execute_query(self, query, **params):
        result = self._results.pop(0)

        async def coro():
            return result

        return coro()


class _Rec:
    def __init__(self, records):
        self.records = records


@pytest.mark.parametrize(
    "exc", [_Boom(SECRET), KeyboardInterrupt(SECRET), SystemExit(SECRET),
            RuntimeError(SECRET)]
)
def test_sync_execute_query_baseexception_is_clean(exc):
    with pytest.raises(RuntimeError, match="^graph query failed$") as info:
        asyncio.run(persist_provenance_metadata(
            _Graphiti(_SyncRaiseDriver(exc)), "ep-1", dict(META)))
    assert SECRET not in str(info.value)


def test_hostile_driver_property_is_clean():
    with pytest.raises(RuntimeError, match="^graph query failed$") as info:
        asyncio.run(persist_provenance_metadata(
            _HostileDriverProperty(), "ep-1", dict(META)))
    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    "exc", [_Boom(SECRET), RuntimeError(SECRET),
            asyncio.CancelledError(SECRET)]
)
def test_hostile_records_on_update_is_malformed(exc):
    driver = _SeqDriver([_HostileRecords(exc)])
    with pytest.raises(ValueError, match="malformed records") as info:
        asyncio.run(persist_provenance_metadata(
            _Graphiti(driver), "ep-1", dict(META)))
    assert SECRET not in str(info.value)


def test_hostile_records_on_empty_meta_probe_is_malformed():
    driver = _SeqDriver([_HostileRecords(_Boom(SECRET))])
    with pytest.raises(ValueError, match="malformed records for provenance probe"):
        asyncio.run(persist_provenance_metadata(_Graphiti(driver), "ep-1", {}))


def test_hostile_records_on_only_if_absent_probe_is_malformed():
    driver = _SeqDriver([_Rec([]), _HostileRecords(_Boom(SECRET))])
    with pytest.raises(ValueError, match="malformed records for provenance probe"):
        asyncio.run(persist_provenance_metadata(
            _Graphiti(driver), "ep-1", dict(META),
            only_if_absent="provenance_agent"))


def test_honest_paths_still_work():
    updated = asyncio.run(persist_provenance_metadata(
        _Graphiti(_SeqDriver([_Rec([{"uuid": "ep-1"}])])), "ep-1", dict(META)))
    assert updated == {"status": "updated", "episode_uuid": "ep-1"}
    unchanged = asyncio.run(persist_provenance_metadata(
        _Graphiti(_SeqDriver([_Rec([{"uuid": "ep-1"}])])), "ep-1", {}))
    assert unchanged == {"status": "unchanged", "episode_uuid": "ep-1"}
    present = asyncio.run(persist_provenance_metadata(
        _Graphiti(_SeqDriver([_Rec([]), _Rec([{"existing": "x"}])])),
        "ep-1", dict(META), only_if_absent="provenance_agent"))
    assert present == {"status": "already_present", "episode_uuid": "ep-1"}


def test_genuine_outer_cancellation_still_propagates():
    class _HangDriver:
        def execute_query(self, query, **params):
            async def coro():
                await asyncio.sleep(60)

            return coro()

    async def go():
        task = asyncio.create_task(persist_provenance_metadata(
            _Graphiti(_HangDriver()), "ep-1", dict(META)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
