"""Hostile __class__ must not escape through late_writes isinstance sites.

Probe 2026-12-17: HOLES=11/16 -- a __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped verbatim
via _genuine_cancellation and _rows (records and record item), and a
__class__=list/tuple spoof crashed base-class reads with raw TypeError.
Real-type classification closes it; honest subclasses still pass.
"""
import asyncio

import pytest

from core.late_writes import _genuine_cancellation, _rows

SECRET = "SECRET-xyz"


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


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self._records = records

    async def execute_query(self, cypher, **kwargs):
        return _Result(self._records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_genuine_cancellation_hostile_class(exc_type):
    assert _genuine_cancellation(_hostile(exc_type)) is False


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("wrap", [lambda h: h, lambda h: [h]])
def test_rows_hostile_class_refused_cleanly(exc_type, wrap):
    with pytest.raises(ValueError) as caught:
        asyncio.run(_rows(_Graphiti(wrap(_hostile(exc_type))), "MATCH"))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [list, tuple, dict, str])
def test_rows_class_spoof_refused_cleanly(cls):
    with pytest.raises(ValueError):
        asyncio.run(_rows(_Graphiti(_spoof(cls)), "MATCH"))


def test_rows_honest_containers_still_pass():
    assert list(asyncio.run(_rows(_Graphiti([{"a": 1}]), "MATCH"))) == [{"a": 1}]
    assert list(asyncio.run(_rows(_Graphiti(({"b": 2},)), "MATCH"))) == [{"b": 2}]

    class MyList(list):
        pass

    assert list(asyncio.run(_rows(_Graphiti(MyList([{"c": 3}])), "MATCH"))) == [{"c": 3}]
    assert _genuine_cancellation(RuntimeError("x")) is False
