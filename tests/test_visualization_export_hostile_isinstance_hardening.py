"""visualization_export hostile __class__: classification must not consult it.

Probed 2026-12-17 (HOLES=27/39, twice): a hostile __class__ property
raising RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped
verbatim through validate_export_path, _exact_str (hence _text_or and
_clean_id), _record_get/_node_from_record and _bounded_records; a spoofed
__class__ == dict crashed the unbound dict.get read with a raw descriptor
TypeError; hostile sync __fspath__/rec.get/iterator BaseExceptions also
leaked. Fixed by real-type classification (_real_isinstance) at all 5
isinstance sites plus fail-closed sync hostile callables; honest
str/dict/Path subclasses still pass and are read via the base class.
"""
import os
from pathlib import Path

import pytest

from visualization import visualization_export as v

SECRET = "SECRET-LEAK-0852"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


@pytest.mark.parametrize("exc", EXCS)
def test_validate_export_path_hostile_class(exc):
    with pytest.raises(ValueError) as ei:
        v.validate_export_path(_hostile(exc))
    assert SECRET not in str(ei.value)


@pytest.mark.parametrize("exc", EXCS)
def test_exact_str_text_clean_id_hostile_class(exc):
    assert v._exact_str(_hostile(exc)) is None
    assert v._text_or(_hostile(exc), "fb") == "fb"
    assert v._clean_id(_hostile(exc)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_record_get_and_node_hostile_class(exc):
    assert v._record_get(_hostile(exc), "uuid") is None
    assert v._node_from_record(_hostile(exc)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_records_hostile_class(exc):
    assert v._bounded_records(_hostile(exc), 10) == ([], True)


def test_viz_spoofed_class_attests_nothing():
    with pytest.raises(ValueError):
        v.validate_export_path(_spoof(str))
    with pytest.raises(ValueError):
        v.validate_export_path(_spoof(os.PathLike))
    assert v._exact_str(_spoof(str)) is None
    assert v._record_get(_spoof(dict), "uuid") is None
    assert v._node_from_record(_spoof(dict)) is None
    assert v._bounded_records(_spoof(str), 10) == ([], True)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_hostile_sync_callables_fail_closed(exc):
    class BadPath(os.PathLike):
        def __fspath__(self):
            raise exc(SECRET)
    with pytest.raises(ValueError) as ei:
        v.validate_export_path(BadPath())
    assert SECRET not in str(ei.value)

    class BadRec:
        def get(self, key):
            raise exc(SECRET)
    assert v._node_from_record(BadRec()) is None

    class BadIter:
        def __iter__(self):
            raise exc(SECRET)
    assert v._bounded_records(BadIter(), 10) == ([], True)


def test_viz_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    assert str(v.validate_export_path(MyStr("/tmp/x.json"))) == "/tmp/x.json"
    assert str(v.validate_export_path(Path("/tmp/x.json"))) == "/tmp/x.json"
    exact = v._exact_str(MyStr("abc"))
    assert exact == "abc" and type(exact) is str
    assert v._record_get(MyDict(uuid="u1"), "uuid") == "u1"
    assert v._bounded_records([1, 2], 10) == ([1, 2], False)
    assert v._bounded_records("abc", 10) == ([], True)
