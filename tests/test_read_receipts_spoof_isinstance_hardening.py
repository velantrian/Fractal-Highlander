"""Read-receipt spoofed __class__ (non-raising) hardening.

The raising-__class__ wave (test_read_receipts_hostile_isinstance_
hardening) guarded isinstance with try/except, but a spoofed
__class__ that simply returns list/tuple/set/frozenset still passed
classification, then the unbound base reads (list.__iter__ etc.)
crashed _rows/issue with a raw TypeError instead of the clean
refusal (2026-12-17 spoof probe: 6/10 holes). Classification is by
real type now: real subclasses still read via the base class,
anything else is honestly "not that type".
"""

import pytest

from core import read_receipts as rr


def _spoof(cls):
    class Spoof:
        @property
        def __class__(self):
            return cls

    return Spoof()


class _FakeDriver:
    def __init__(self, records):
        self._records = records

    def execute_query(self, cypher, **params):
        async def go():
            class R:
                pass

            r = R()
            r.records = self._records
            return r

        return go()


class _FakeGraphiti:
    def __init__(self, records):
        self.driver = _FakeDriver(records)


@pytest.mark.parametrize("cls", [list, tuple, set, frozenset])
@pytest.mark.asyncio
async def test_rows_records_spoof_refused(cls):
    assert await rr._rows(_FakeGraphiti(_spoof(cls)), "MATCH", 1) is None


@pytest.mark.parametrize("cls", [list, tuple])
@pytest.mark.asyncio
async def test_issue_items_spoof_refused(cls):
    out = await rr.issue_read_receipt(
        _FakeGraphiti([]), user_id="owner", tool="tool", items=_spoof(cls))
    assert out is None


def test_delivered_text_spoof_str_refused():
    assert rr.delivered_text(_spoof(str), "real", None) == ""


@pytest.mark.asyncio
async def test_verify_source_ids_spoof_bad_request():
    with pytest.raises(rr.ReadReceiptRejected) as caught:
        await rr.verify_read_receipt(
            _FakeGraphiti([]), user_id="owner", receipt_id="r1",
            source_ids=_spoof(list))
    assert caught.value.code == "bad_request"


@pytest.mark.asyncio
async def test_merge_receipt_spoof_refused():
    out = await rr.merge_lineage_into_existing(
        _FakeGraphiti([]), group_id="g1", fingerprint="fp1",
        content="hello", receipt=_spoof(rr.VerifiedReceipt), user_id="owner")
    assert out is False


@pytest.mark.asyncio
async def test_rows_spoof_with_inventing_iter_refused():
    class SpoofIterable:
        @property
        def __class__(self):
            return list

        def __iter__(self):
            return iter([{"u": "owner"}])

    assert await rr._rows(_FakeGraphiti(SpoofIterable()), "MATCH", 1) is None


@pytest.mark.asyncio
async def test_rows_honest_generator_unchanged():
    def gen():
        yield {"u": "owner"}

    assert await rr._rows(_FakeGraphiti(gen()), "MATCH", 1) == [{"u": "owner"}]


@pytest.mark.asyncio
async def test_rows_honest_subclasses_unchanged():
    class MyList(list):
        pass

    class MyTuple(tuple):
        pass

    assert await rr._rows(
        _FakeGraphiti(MyList([{"u": "owner"}])), "MATCH", 1) == [{"u": "owner"}]
    assert await rr._rows(
        _FakeGraphiti(MyTuple(({"u": "owner"},))), "MATCH", 1) == [{"u": "owner"}]
    assert await rr._rows(_FakeGraphiti([{"u": "owner"}]), "MATCH", 1) == [
        {"u": "owner"}]
