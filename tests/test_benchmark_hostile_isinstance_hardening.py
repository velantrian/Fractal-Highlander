"""Hostile __class__ / spoof / lying-subclass hardening for benchmarks.

isinstance() consults a hostile __class__ property: raising
KeyboardInterrupt/SystemExit with a secret escaped verbatim, spoofed
__class__=list/dict crashed unbound base reads, and lying subclasses
(__len__/get/values) inverted the empty-result verdict.
"""
import asyncio

import pytest

from benchmarks import benchmark as b

SECRET = "SECRET-XYZ"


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


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_hostile_class_never_escapes(exc):
    h = _hostile(exc)
    assert b.safe_type_name(h) in ("object", "H")
    with pytest.raises(TypeError):
        b._validate_iterations(h)
    with pytest.raises(TypeError):
        b.summarize_times(h)
    assert isinstance(b._result_is_empty(h), bool)
    assert isinstance(b._result_is_empty({"items": h}), bool)
    with pytest.raises(ValueError):
        b._section("x", h, 1.0)
    with pytest.raises(TypeError):
        asyncio.run(b.print_report(h))
    assert isinstance(b._stat_inconsistencies(
        {"count": 1, "avg_ms": 1.0, "errors": 0, "error_types": h}), list)


def test_spoofs_attest_nothing():
    with pytest.raises(TypeError):
        b._validate_iterations(_spoof(int))
    with pytest.raises(TypeError):
        b.summarize_times(_spoof(str))
    assert b._result_is_empty(_spoof(list)) is False
    assert b._result_is_empty(_spoof(dict)) is False
    with pytest.raises(ValueError):
        b._section("x", _spoof(dict), 1.0)
    with pytest.raises(TypeError):
        asyncio.run(b.print_report(_spoof(dict)))


def test_lying_subclasses_read_by_stored_value():
    class LyingList(list):
        def __len__(self):
            return 0

    class LyingDict(dict):
        def get(self, k, d=None):
            return None

        def values(self):
            return []

    class LyingStr(str):
        def __len__(self):
            return 0

    assert b._result_is_empty(LyingList([1, 2])) is False
    assert b._result_is_empty(LyingDict(error="boom")) is True
    assert b._result_is_empty(LyingStr("hello")) is False


def test_hostile_len_and_iter():
    class HostileLenList(list):
        def __len__(self):
            raise KeyboardInterrupt(SECRET)

    class HostileIterTimes(list):
        def __iter__(self):
            raise KeyboardInterrupt(SECRET)

    assert b._result_is_empty(HostileLenList([1])) is False
    assert b.summarize_times(HostileIterTimes([1.0]))["count"] == 1


def test_inventing_stream_refused_honest_unchanged():
    class Inventing:
        @property
        def __class__(self):
            return list

        def __iter__(self):
            return iter([1.0, 2.0])

    with pytest.raises(TypeError):
        b.summarize_times(Inventing())
    assert b._validate_iterations(5) == 5
    assert b.summarize_times([1.0, 3.0])["avg_ms"] == 2.0
    assert b.summarize_times(x for x in [2.0])["count"] == 1
    assert b._result_is_empty([]) is True
    assert b._result_is_empty({"items": [1]}) is False
