"""Recall-telemetry BaseException source mirror (2026-12-17).

Probe HOLES=28/28: sync caller-code surfaces (record get property/
getter/getitem, result.records property and mid-stream iteration,
graphiti.driver property, driver.execute_query sync evaluation,
object_uuids iter/next) caught only Exception, so forged
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with a secret-bearing message, and a forged sync CancelledError
masqueraded as outer cancellation though no query was attempted.
Sync surfaces now fail closed clean; genuine outer cancellation
through the await arm still propagates.
"""
import asyncio

import pytest

from core import recall_telemetry as rt

SECRET = "SECRET-LEAK-0445"


class _Forged(BaseException):
    pass


def _exc(kind):
    return {"ki": KeyboardInterrupt, "se": SystemExit,
            "forged": _Forged}[kind](SECRET)


KINDS = ["ki", "se", "forged"]


@pytest.mark.parametrize("kind", KINDS)
def test_record_get_property_fails_closed(kind):
    class R:
        @property
        def get(self):
            raise _exc(kind)
    assert rt._record_get(R(), "k") is None


@pytest.mark.parametrize("kind", KINDS)
def test_record_get_getter_fails_closed(kind):
    class R:
        def get(self, k):
            raise _exc(kind)
    assert rt._record_get(R(), "k") is None


@pytest.mark.parametrize("kind", KINDS)
def test_record_get_item_fails_closed(kind):
    class R:
        get = None
        def __getitem__(self, k):
            raise _exc(kind)
    assert rt._record_get(R(), "k") is None


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_records_property_fails_closed(kind):
    class Res:
        @property
        def records(self):
            raise _exc(kind)
    assert rt._bounded_records(Res()) == []


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_records_mid_stream_fails_closed(kind):
    def gen():
        yield {"a": 1}
        raise _exc(kind)
    assert rt._bounded_records(type("X", (), {"records": gen()})()) == []


@pytest.mark.parametrize("kind", KINDS)
def test_driver_property_fails_clean(kind):
    class G:
        @property
        def driver(self):
            raise _exc(kind)
    with pytest.raises(RuntimeError) as caught:
        rt._driver_of(G())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", KINDS + ["cancel"])
def test_execute_sync_surface_fails_clean(kind):
    class D:
        def execute_query(self, q, **k):
            raise asyncio.CancelledError(SECRET) if kind == "cancel" else _exc(kind)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(rt._execute(D(), "q"))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", KINDS)
def test_record_recall_iter_fails_clean(kind):
    class Bad:
        def __iter__(self):
            raise _exc(kind)
    with pytest.raises(ValueError) as caught:
        asyncio.run(rt.record_recall(object(), user_id="u1",
                                     query="hello", object_uuids=Bad()))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", KINDS)
def test_record_recall_next_fails_clean(kind):
    def gen():
        yield "obj1"
        raise _exc(kind)
    with pytest.raises(ValueError) as caught:
        asyncio.run(rt.record_recall(object(), user_id="u1",
                                     query="hello", object_uuids=gen()))
    assert SECRET not in str(caught.value)


def test_honest_controls():
    assert rt._record_get({"k": 5}, "k") == 5
    assert rt._bounded_records(
        type("X", (), {"records": [{"a": 1}]})()) == [{"a": 1}]

    class D:
        async def execute_query(self, q, **k):
            return "ok"
    assert asyncio.run(rt._execute(D(), "q")) == "ok"


def test_genuine_outer_cancellation_propagates():
    async def scenario():
        class D:
            async def execute_query(self, q, **k):
                await asyncio.sleep(60)
        task = asyncio.ensure_future(rt._execute(D(), "q"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
