"""Observer _plain cache-key argument hardening (2026-12-17 probe).

The pure-function cache keyed on (text, max_chars, fold_ws,
verbatim) without validating the non-text arguments: a hostile
max_chars object leaked its hash/bool BaseException (secret
included) through the cache lookup, and bool/float caps relied on
cache-key equality instead of an explicit contract.  Exact int
cap and exact bool flags are now required before any cache access;
honest calls are unchanged.
"""
import pytest

from core.observer import _plain, _plain_id


class _Evil:
    def __hash__(self):
        raise KeyboardInterrupt("SECRET")

    def __eq__(self, other):
        raise KeyboardInterrupt("SECRET")

    def __bool__(self):
        raise KeyboardInterrupt("SECRET")

    def __lt__(self, other):
        raise KeyboardInterrupt("SECRET")


@pytest.mark.parametrize("bad", [_Evil(), True, 2.0, "2", None, -1])
def test_plain_hostile_cap_refused_clean(bad):
    with pytest.raises(ValueError):
        _plain("ab", bad)


@pytest.mark.parametrize("bad", [_Evil(), True, 2.0, "2", None, -1])
def test_plain_id_hostile_cap_refused_clean(bad):
    with pytest.raises(ValueError):
        _plain_id("e1", bad)


@pytest.mark.parametrize("kwargs", [{"fold_ws": _Evil()},
                                    {"verbatim": _Evil()},
                                    {"fold_ws": 1},
                                    {"verbatim": 0}])
def test_plain_hostile_flags_refused_clean(kwargs):
    with pytest.raises(ValueError):
        _plain("ab", 2, **kwargs)


def test_honest_calls_unchanged():
    assert _plain("ab", 2) == "ab"
    assert _plain("a  b", 10, fold_ws=True) == "a b"
    assert _plain("ab", 2, verbatim=True) == "ab"
    assert _plain_id("e1", 2) == "e1"
    with pytest.raises(ValueError):
        _plain("abc", 2)
