"""dedupe hostile isinstance hardening (2026-12-17, Gemini curator task).

Plain isinstance consulted a hostile ``__class__`` property, so a
KeyboardInterrupt carrying a secret escaped verbatim from
_plain/_bounded_rows/duplicate_groups/_plain_datetime, and a spoofed
``__class__ = str/list/dict/datetime`` crashed the unbound base-class
read with a raw TypeError. Classification is by real type now
(_real_isinstance); honest subclasses still pass and read via the
base class. Probe before fix: 8/11 holes; after: 0/11.
"""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import queries.dedupe as d

SECRET = "SECRET_XYZ"


def _hostile(exc_type=KeyboardInterrupt):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_plain_hostile_class_fails_closed(exc):
    assert d._plain(_hostile(exc), 100) is None


def test_plain_spoofed_str_refused():
    assert d._plain(_spoof(str), 100) is None


def test_plain_honest_subclass_rebuilt():
    class MyStr(str):
        pass

    out = d._plain(MyStr("abc"), 100)
    assert out == "abc" and type(out) is str


@pytest.mark.parametrize("make", [lambda: _hostile(), lambda: _spoof(list),
                                  lambda: _spoof(tuple), lambda: _spoof(dict),
                                  lambda: _spoof(str)],
                         ids=["hostile", "spoof-list", "spoof-tuple",
                              "spoof-dict", "spoof-str"])
def test_bounded_rows_hostile_and_spoof_empty(make):
    assert d._bounded_rows(make()) == []


def test_bounded_rows_honest_subclasses_snapshot():
    class MyList(list):
        pass

    class MyTuple(tuple):
        pass

    assert d._bounded_rows(MyList([1, 2])) == [1, 2]
    assert d._bounded_rows(MyTuple((3, 4))) == [3, 4]


def test_duplicate_groups_hostile_and_spoof_rows_skipped():
    assert d.duplicate_groups([_hostile(), _spoof(dict)]) == []


def test_duplicate_groups_honest_dict_subclass_still_groups():
    class MyDict(dict):
        pass

    rows = [MyDict(uuid="u1", group_id="g1", text="hello world"),
            MyDict(uuid="u2", group_id="g1", text="hello world")]
    assert len(d.duplicate_groups(rows)) == 1


def test_result_count_spoofed_record_not_attested():
    with pytest.raises(RuntimeError):
        d._result_count(SimpleNamespace(records=[_spoof(dict)]))


def test_result_count_hostile_records_not_attested():
    with pytest.raises(RuntimeError):
        d._result_count(SimpleNamespace(records=_hostile()))


def test_result_count_honest_dict_subclass_attested():
    class MyDict(dict):
        pass

    assert d._result_count(SimpleNamespace(records=[MyDict(updated=1)])) == 1


def test_plain_datetime_hostile_and_spoof_refused():
    assert d._plain_datetime(_hostile()) is None
    assert d._plain_datetime(_spoof(datetime)) is None


def test_plain_datetime_honest_subclass_rebuilt():
    class MyDT(datetime):
        pass

    out = d._plain_datetime(MyDT(2026, 12, 17, tzinfo=timezone.utc))
    assert type(out) is datetime and out.year == 2026


def test_purge_deleted_spoofed_record_not_attested():
    class Driver:
        async def execute_query(self, *a, **k):
            return SimpleNamespace(records=[_spoof(dict)])

    with pytest.raises(RuntimeError):
        asyncio.run(d.purge_deleted(Driver(), 30, group_id="g1"))
