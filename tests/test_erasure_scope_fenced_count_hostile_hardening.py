"""Hardening: hostile __class__/getattr/get vs erasure_scope._fenced_count.

The fence read consulted isinstance(record, dict), getattr(result,
"records") and record.get unguarded, so a hostile property raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with its secret past every caller's except Exception, and a
__class__=dict spoof crashed raw in dict.get (probe HOLES=13/22 x2,
2026-12-17). Classification is by real type and the whole sync read
fails closed with the clean fence message; honest dict / driver
Record counts still pass, a dict subclass still cannot forge.
"""
import pytest

from core.erasure_scope import ErasureFenceChanged, _fenced_count

SECRET = "SECRET-LEAK-9b1c"


class _Custom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, RuntimeError, _Custom]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        __class__ = cls
    return S()


class _Result:
    def __init__(self, records):
        self.records = records


def _refused_clean(fn):
    with pytest.raises(ErasureFenceChanged) as caught:
        fn()
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_record_refused_cleanly(exc):
    _refused_clean(lambda: _fenced_count(_Result([_hostile(exc)]), 3))


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_records_property_refused_cleanly(exc):
    class R:
        @property
        def records(self):
            raise exc(SECRET)
    _refused_clean(lambda: _fenced_count(R(), 3))


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_record_get_refused_cleanly(exc):
    class Rec:
        def get(self, key):
            raise exc(SECRET)
    _refused_clean(lambda: _fenced_count(_Result([Rec()]), 3))


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_value_refused_cleanly(exc):
    _refused_clean(lambda: _fenced_count(_Result([{"n": _hostile(exc)}]), 3))


def test_forged_fence_exception_does_not_leak():
    class Rec:
        def get(self, key):
            raise ErasureFenceChanged(SECRET)
    _refused_clean(lambda: _fenced_count(_Result([Rec()]), 3))


def test_spoofed_dict_record_refused_cleanly():
    _refused_clean(lambda: _fenced_count(_Result([_spoof(dict)]), 3))


def test_spoofed_int_value_refused_cleanly():
    _refused_clean(lambda: _fenced_count(_Result([{"n": _spoof(int)}]), 3))


def test_dict_subclass_still_cannot_forge():
    class MyDict(dict):
        def get(self, key, default=None):
            return 3
    _refused_clean(lambda: _fenced_count(_Result([MyDict(n=99)]), 3))


def test_honest_counts_still_pass():
    class Rec:
        def get(self, key):
            return 3
    _fenced_count(_Result([{"n": 3}]), 3)
    _fenced_count(_Result(({"n": 3},)), 3)
    _fenced_count(_Result([Rec()]), 3)
