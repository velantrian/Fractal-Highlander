"""Hostile __class__ must not leak past memory_ops (2026-12-17).

Probed HOLES=17/23: a hostile __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped
verbatim via raw isinstance in _plain, _label_cut, _bounded_bucket,
_bucket_capped, _canon_marker and _resolve_scopes; __class__ spoofs
(str/list/tuple) crashed base-class reads. Classification is by real
type now (_real_isinstance); honest subclasses still pass.
"""
import pytest

from core import memory_ops as m

SECRET = "SECRET-LEAK-0825"
HOSTILE = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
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


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_plain_hostile_class(exc_type):
    assert m._plain(_hostile(exc_type), 100) is None


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_label_cut_hostile_class(exc_type):
    assert m._label_cut(_hostile(exc_type)) is False


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_buckets_hostile_class(exc_type):
    assert m._bounded_bucket(_hostile(exc_type)) == []
    assert m._bucket_capped(_hostile(exc_type)) == ([], False)


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_canon_marker_hostile_class(exc_type):
    assert m._canon_marker(_hostile(exc_type)) == ""


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_resolve_scopes_hostile_class(exc_type):
    svc = object.__new__(m.MemoryOps)
    with pytest.raises(ValueError):
        svc._resolve_scopes(_hostile(exc_type))


def test_spoofs_attest_nothing():
    assert m._plain(_spoof(str), 100) is None
    assert m._label_cut(_spoof(str)) is False
    assert m._bounded_bucket(_spoof(list)) == []
    assert m._bounded_bucket(_spoof(tuple)) == []
    assert m._canon_marker(_spoof(str)) == ""
    svc = object.__new__(m.MemoryOps)
    with pytest.raises(ValueError):
        svc._resolve_scopes(_spoof(list))


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    assert m._plain(MyStr("abc"), 100) == "abc"
    assert m._label_cut(MyStr("x" * 600)) is True
    assert m._bounded_bucket(MyList([1, 2])) == [1, 2]
    assert m._bounded_bucket((1, 2)) == [1, 2]
    assert m._real_isinstance(True, bool)
    assert not m._real_isinstance(1, bool)
