"""Hostile __class__ must not leak past memory_doctor (2026-12-17).

Probed HOLES=8/8: a hostile __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped
verbatim via isinstance in _error_details (the sanitiser itself)
and the deep-mode check; a __class__=bool spoof started the
provider-backed deep probe and a __class__=TimeoutError spoof
forged the timeout line. Classification is by real type now.
"""
import asyncio

import pytest

from core.memory_doctor import _error_details, collect_memory_status

SECRET = "SECRET-LEAK-0810"
HOSTILE = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H()


def _hostile_exc(exc_type):
    class H(Exception):
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H("x")


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_error_details_hostile_class_does_not_leak(exc_type):
    details = _error_details(_hostile_exc(exc_type))
    assert SECRET not in details[0]
    assert "probe exceeded" not in details[0]


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_deep_hostile_class_refused_cleanly(exc_type):
    with pytest.raises(ValueError, match="deep must be a bool"):
        asyncio.run(collect_memory_status(object(), deep=_hostile(exc_type)))


def test_deep_bool_spoof_refused():
    class SpoofBool:
        __class__ = bool

        def __bool__(self):
            return True

    with pytest.raises(ValueError, match="deep must be a bool"):
        asyncio.run(collect_memory_status(object(), deep=SpoofBool()))


def test_timeout_spoof_not_forged():
    class SpoofTimeout(Exception):
        __class__ = TimeoutError

    assert "probe exceeded" not in _error_details(SpoofTimeout("x"))[0]


def test_honest_paths_unchanged():
    assert _error_details(TimeoutError()) == [
        "TimeoutError: probe exceeded its time budget"]

    class MyTimeout(TimeoutError):
        pass

    assert "probe exceeded" in _error_details(MyTimeout())[0]
    assert _error_details(RuntimeError("boom")) == ["RuntimeError"]
    with pytest.raises(ValueError, match="deep must be a bool"):
        asyncio.run(collect_memory_status(object(), deep=1))
