"""Read-receipt BaseException source-mirror hardening.

Sync caller-code surfaces (record keys()/__getitem__, driver
descriptor/execute_query before bounded_await sees a coroutine,
result.records property, records stream __iter__/__next__,
VerifiedReceipt subclass properties) caught only Exception, so a
forged KeyboardInterrupt/SystemExit/custom BaseException escaped
verbatim with its secret-bearing message, and a forged sync
CancelledError masqueraded as outer cancellation (probed
2026-12-17, HOLES=30/30; same mirror closed in memory_doctor,
derived_graph, authorship, bootstrap). These surfaces have no
await point, so no genuine cancellation is swallowed; genuine
outer cancellation of _rows still propagates.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core import read_receipts as rr

SECRET = "SECRET-XYZ"


class _Evil(BaseException):
    pass


def _forged(kind):
    return {"ki": KeyboardInterrupt(SECRET), "se": SystemExit(SECRET),
            "evil": _Evil(SECRET),
            "cancel": asyncio.CancelledError(SECRET)}[kind]


KINDS = ["ki", "se", "evil"]


@pytest.mark.parametrize("kind", KINDS + ["cancel"])
def test_plain_row_keys_baseexception(kind):
    class R:
        def keys(self):
            raise _forged(kind)
    assert rr._plain_row(R()) is None


@pytest.mark.parametrize("kind", KINDS)
def test_plain_row_getitem_baseexception(kind):
    class R:
        def keys(self):
            return ["u"]
        def __getitem__(self, k):
            raise _forged(kind)
    assert rr._plain_row(R()) is None


@pytest.mark.parametrize("kind", KINDS)
def test_plain_row_keys_next_baseexception(kind):
    class R:
        def keys(self):
            def gen():
                yield "u"
                raise _forged(kind)
            return gen()
        def __getitem__(self, k):
            return "owner"
    assert rr._plain_row(R()) is None


@pytest.mark.parametrize("kind", KINDS + ["cancel"])
@pytest.mark.asyncio
async def test_rows_sync_execute_baseexception(kind):
    class Drv:
        def execute_query(self, *a, **k):
            raise _forged(kind)
    assert await rr._rows(SimpleNamespace(driver=Drv()), "Q", 1) is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.asyncio
async def test_rows_driver_property_baseexception(kind):
    class G:
        @property
        def driver(self):
            raise _forged(kind)
    assert await rr._rows(G(), "Q", 1) is None


@pytest.mark.parametrize("kind", KINDS + ["cancel"])
@pytest.mark.asyncio
async def test_rows_records_property_baseexception(kind):
    class Res:
        @property
        def records(self):
            raise _forged(kind)
    class Drv:
        async def execute_query(self, *a, **k):
            return Res()
    assert await rr._rows(SimpleNamespace(driver=Drv()), "Q", 1) is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.asyncio
async def test_rows_records_next_baseexception(kind):
    class Drv:
        async def execute_query(self, *a, **k):
            def gen():
                yield {"u": "owner"}
                raise _forged(kind)
            return SimpleNamespace(records=gen())
    assert await rr._rows(SimpleNamespace(driver=Drv()), "Q", 5) is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.asyncio
async def test_rows_records_iter_baseexception(kind):
    class BadIter:
        def __iter__(self):
            raise _forged(kind)
    class Drv:
        async def execute_query(self, *a, **k):
            return SimpleNamespace(records=BadIter())
    assert await rr._rows(SimpleNamespace(driver=Drv()), "Q", 5) is None


@pytest.mark.parametrize("kind", KINDS)
def test_checks_sources_property_baseexception(kind):
    class VR(rr.VerifiedReceipt):
        @property
        def sources(self):
            raise _forged(kind)
    with pytest.raises(ValueError):
        rr.VerifiedReceipt.checks(object.__new__(VR))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.asyncio
async def test_merge_receipt_property_baseexception(kind):
    class VR(rr.VerifiedReceipt):
        @property
        def receipt_id(self):
            raise _forged(kind)
    assert await rr.merge_lineage_into_existing(
        None, group_id="g1", fingerprint="fp1", content="hello",
        receipt=object.__new__(VR), user_id="owner") is False


def test_controls_plain_row_and_checks():
    assert rr._plain_row({"u": "owner"}) == {"u": "owner"}
    vr = rr.VerifiedReceipt("r1", 0, ({"type": "Episodic", "uuid": "s1",
                                       "group_id": None, "text": "hello"},),
                            ("s1",))
    checks = rr.VerifiedReceipt.checks(vr)
    assert [c["uuid"] for c in checks] == ["s1"]


@pytest.mark.asyncio
async def test_rows_honest_and_outer_cancellation():
    class Drv:
        async def execute_query(self, *a, **k):
            return SimpleNamespace(records=[{"u": "owner"}])
    assert await rr._rows(SimpleNamespace(driver=Drv()), "Q", 5) == [{"u": "owner"}]

    class Slow:
        async def execute_query(self, *a, **k):
            await asyncio.sleep(30)
    task = asyncio.create_task(
        rr._rows(SimpleNamespace(driver=Slow()), "Q", 1))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
