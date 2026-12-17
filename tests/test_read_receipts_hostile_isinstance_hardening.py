"""Read-receipt hostile __class__ (isinstance) hardening.

isinstance consults __class__; a property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException with a
secret escaped verbatim at every unwrapped site: delivered_text
summary, _rows records container, issue items and item, verify
source_ids, merge receipt (2026-12-17 probe: 24/32 leaked; sha and
_plain_row were already guarded controls). Sync pure classification,
no await point: a forged BaseException is "not that type", an honest
refusal, never an attestation. Same mirror as core/dedupe_review.
"""

import pytest

from core import read_receipts as rr

SECRET = "SECRET-LEAK-0712"


class _CustomBase(BaseException):
    pass


def _evil(exc_type):
    class Evil:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return Evil()


_EXC_TYPES = [RuntimeError, KeyboardInterrupt, SystemExit, _CustomBase]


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


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_delivered_text_hostile_class_refused(exc_type):
    assert rr.delivered_text(_evil(exc_type), "real", None) == ""


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_delivered_text_legit_unchanged(exc_type):
    assert rr.delivered_text("shown", "other", None) == "shown"
    assert rr.delivered_text("", "content", None) == "content"
    assert rr.delivered_text(None, None, "name") == "name"


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.asyncio
async def test_issue_items_hostile_class_refused(exc_type):
    out = await rr.issue_read_receipt(
        _FakeGraphiti([]), user_id="owner", tool="tool",
        items=_evil(exc_type))
    assert out is None


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.asyncio
async def test_issue_item_hostile_class_dropped(exc_type):
    out = await rr.issue_read_receipt(
        _FakeGraphiti([]), user_id="owner", tool="tool",
        items=[_evil(exc_type)])
    assert out is None


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.asyncio
async def test_verify_source_ids_hostile_class_bad_request(exc_type):
    with pytest.raises(rr.ReadReceiptRejected) as caught:
        await rr.verify_read_receipt(
            _FakeGraphiti([]), user_id="owner", receipt_id="r1",
            source_ids=_evil(exc_type))
    assert caught.value.code == "bad_request"
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.asyncio
async def test_merge_receipt_hostile_class_refused(exc_type):
    out = await rr.merge_lineage_into_existing(
        _FakeGraphiti([]), group_id="g1", fingerprint="fp1",
        content="hello", receipt=_evil(exc_type), user_id="owner")
    assert out is False


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.asyncio
async def test_rows_records_hostile_class_refused(exc_type):
    # Refused outright, never falls through to a generic __iter__.
    class EvilIterable:
        @property
        def __class__(self):
            raise exc_type(SECRET)

        def __iter__(self):
            return iter([{"u": "owner"}])

    assert await rr._rows(_FakeGraphiti(EvilIterable()), "MATCH", 1) is None
    assert await rr._rows(_FakeGraphiti(_evil(exc_type)), "MATCH", 1) is None


@pytest.mark.asyncio
async def test_rows_legit_containers_unchanged():
    row = {"u": "owner"}
    assert await rr._rows(_FakeGraphiti([row]), "MATCH", 1) == [row]
    assert await rr._rows(_FakeGraphiti((row,)), "MATCH", 1) == [row]
    assert await rr._rows(_FakeGraphiti(iter([row])), "MATCH", 1) == [row]
    assert await rr._rows(_FakeGraphiti("nope"), "MATCH", 1) is None
    assert await rr._rows(_FakeGraphiti(None), "MATCH", 1) is None
