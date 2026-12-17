"""Ingest-atomicity result.records / row.get hostile-driver mirror.

The sync-driver fix converted BaseException from evaluating
execute_query(...), but the returned result was still trusted:
result.records property / list subclass raised
KeyboardInterrupt/SystemExit/custom BaseException verbatim, and
records="x" / 123 was truthy so bool() attested a release/discard/
mark that never happened (probed 2026-12-17: 10/10 shapes).
Rows are the same surface via .get.
"""
import asyncio

import pytest

from core.ingest_atomicity import (
    read_ingest_claim, release_ingest_claim,
)

SECRET = "bolt://user:SECRET@host"


class _Boom(BaseException):
    pass


def _graphiti(result):
    class _Driver:
        async def execute_query(self, query, **params):
            return result

    class _G:
        driver = _Driver()

    return _G()


class _Res:
    def __init__(self, records):
        self.records = records


def _release(result):
    return release_ingest_claim(
        _graphiti(result), group_id="g", fingerprint="f",
        token="t", confirmed_no_write=True)


def _read(result):
    return read_ingest_claim(
        _graphiti(result), group_id="g", fingerprint="f")


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, _Boom])
def test_records_property_baseexception_is_clean(exc_type):
    class _Hostile:
        @property
        def records(self):
            raise exc_type(SECRET)

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_release(_Hostile()))
    assert str(caught.value) == "graph query failed"
    assert SECRET not in str(caught.value)


def test_records_list_subclass_refused():
    class _EvilList(list):
        def __bool__(self):
            raise SystemExit(SECRET)

        __len__ = __bool__

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_release(_Res(_EvilList([1]))))
    assert str(caught.value) == "graph query failed"


@pytest.mark.parametrize("records", ["x", 123, None, {"released": 1}, True])
def test_non_list_records_attest_nothing(records):
    # Truthy non-list records once attested a release via bool().
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_release(_Res(records)))
    assert str(caught.value) == "graph query failed"
    with pytest.raises(RuntimeError):
        asyncio.run(_read(_Res(records)))


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, _Boom])
def test_row_get_baseexception_is_clean(exc_type):
    class _EvilRow:
        def get(self, key):
            raise exc_type(SECRET)

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_read(_Res([_EvilRow()])))
    assert str(caught.value) == "graph query failed"
    assert SECRET not in str(caught.value)


def test_non_mapping_row_is_clean():
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_read(_Res([42])))
    assert str(caught.value) == "graph query failed"


def test_honest_controls_unchanged():
    assert asyncio.run(_release(_Res([{"released": 1}]))) is True
    assert asyncio.run(_release(_Res([]))) is False
    assert asyncio.run(_release(_Res(({"released": 1},)))) is True
    assert asyncio.run(_read(_Res([])))["status"] == "unknown"
    # Two rows still read as not-exactly-one, never as the first row.
    two = [{"state": "PENDING"}, {"state": "PENDING"}]
    assert asyncio.run(_read(_Res(two)))["status"] == "unknown"
    out = asyncio.run(_read(_Res([{"state": "PENDING"}])))
    assert out["status"] == "unconfirmed"
    assert out["state"] == "PENDING"
