"""late_writes: hostile BaseException from driver surface must not escape.

2026-12-17 probe HOLES=7/7: sync graphiti.driver/execute_query property
and sync raise, result.records property, hostile records stream and row
mapping all let KeyboardInterrupt/SystemExit/custom BaseException escape
verbatim with secret (bounded_await only converts inside the awaitable);
finish_chat_attempts broke its never-raises contract the same way.
Genuine outer cancellation still propagates.
"""
import asyncio
from collections.abc import Mapping

import pytest

from core import late_writes as lw

SECRET = "SECRET-xyz"


class Boom(BaseException):
    pass


def _graphiti(driver):
    return type("G", (), {"driver": driver})()


def _driver_returning(result):
    class D:
        def execute_query(self, *a, **k):
            async def c():
                return result
            return c()
    return D()


@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET)])
def test_sync_driver_property_baseexception_clean(exc):
    class G:
        @property
        def driver(self):
            raise exc
    with pytest.raises(RuntimeError, match="late-write driver query failed") as ei:
        asyncio.run(lw._rows(G(), "q"))
    assert SECRET not in str(ei.value)


@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET), Boom(SECRET)])
def test_sync_execute_query_raise_clean(exc):
    class D:
        def execute_query(self, *a, **k):
            raise exc
    with pytest.raises(RuntimeError, match="late-write driver query failed"):
        asyncio.run(lw._rows(_graphiti(D()), "q"))


def test_records_property_baseexception_clean():
    class R:
        @property
        def records(self):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(RuntimeError, match="late-write driver query failed"):
        asyncio.run(lw._rows(_graphiti(_driver_returning(R())), "q"))


def test_records_property_forged_cancel_not_outer():
    class R:
        @property
        def records(self):
            raise asyncio.CancelledError(SECRET)
    with pytest.raises(RuntimeError, match="late-write driver query failed"):
        asyncio.run(lw._rows(_graphiti(_driver_returning(R())), "q"))


def test_hostile_records_stream_clean():
    def stream():
        yield {"id": "a1"}
        raise Boom(SECRET)
    result = type("R", (), {"records": stream()})()
    with pytest.raises(ValueError, match="malformed driver records"):
        asyncio.run(lw._rows(_graphiti(_driver_returning(result)), "q"))


def test_hostile_row_mapping_clean():
    class Row(Mapping):
        def __getitem__(self, k):
            return "a1"
        def __iter__(self):
            raise SystemExit(SECRET)
        def __len__(self):
            return 1
    result = type("R", (), {"records": [Row()]})()
    with pytest.raises(ValueError, match="malformed driver record"):
        asyncio.run(lw._rows(_graphiti(_driver_returning(result)), "q"))


def test_honest_rows_unchanged():
    result = type("R", (), {"records": [{"id": "a1"}]})()
    rows = asyncio.run(lw._rows(_graphiti(_driver_returning(result)), "q"))
    assert rows == [{"id": "a1"}] and rows.truncated is False


def test_finish_never_raises_on_hostile_driver():
    class G:
        @property
        def driver(self):
            raise KeyboardInterrupt(SECRET)
    asyncio.run(lw.finish_chat_attempts(
        G(), [{"id": "a1", "group": "g1", "uuid": "u1", "revision": 0}],
        completed=True))


def test_genuine_outer_cancellation_propagates():
    class D:
        def execute_query(self, *a, **k):
            async def c():
                await asyncio.sleep(60)
            return c()
    async def run():
        task = asyncio.create_task(lw._rows(_graphiti(D()), "q"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())


def test_live_neo4j_record_is_read_as_a_row():
    # neo4j.Record subclasses tuple: the pair-sequence refusal rejected
    # every real row, so against a live database nothing ever settled.
    from neo4j import Record

    result = type("R", (), {"records": [Record([("id", "a1"), ("n", 1)])]})()
    rows = asyncio.run(lw._rows(_graphiti(_driver_returning(result)), "q"))
    assert rows == [{"id": "a1", "n": 1}]


def test_tuple_rows_other_than_the_drivers_own_record_stay_refused():
    from neo4j import Record

    class Forged(Record):
        def keys(self):
            return ["id"]

        def __getitem__(self, key):
            return "never-stored"

    for bad in (Forged(), (("id", "a1"),), [("id", "a1")]):
        result = type("R", (), {"records": [bad]})()
        with pytest.raises(ValueError, match="malformed driver record"):
            asyncio.run(lw._rows(_graphiti(_driver_returning(result)), "q"))
