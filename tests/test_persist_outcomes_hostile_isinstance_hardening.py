"""Hardening: hostile __class__ vs persist_outcomes classification gates.

_plain_bounded/_plain_dict used isinstance, which consults __class__:
a hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped verbatim with its secret through every entry
point (persist_id, user_id, outcome, status, error, episode_uuid,
chunks, kind), and a __class__=str/dict spoof passed isinstance only
to crash raw in str.__len__/dict.__len__ (probe HOLES=38/38 x2,
2026-12-17). Classification is by real type now; real str/dict
subclasses still read through the base class, honest records stand.
"""
import pytest

from core import persist_outcomes as po

SECRET = "SECRET-LEAK-0745"


class _Custom(BaseException):
    pass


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


@pytest.fixture(autouse=True)
def _clean():
    po.clear()
    yield
    po.clear()


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_plain_gates_hostile_class_fail_closed(exc):
    assert po._plain_bounded(_hostile(exc), 10) is None
    assert po._plain_dict(_hostile(exc), 4) is None


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_record_get_hostile_class_fail_closed(exc):
    assert po.record(_hostile(exc), {"status": "pending"}) is False
    assert po.record("chat:abc123", _hostile(exc)) is False
    assert po.record("chat:abc123", {"status": "pending"},
                     user_id=_hostile(exc)) is False
    assert po.record("chat:abc123", {"status": _hostile(exc)}) is False
    assert po.get(_hostile(exc)) is None


def test_spoofed_class_fails_closed():
    assert po._plain_bounded(_spoof(str), 10) is None
    assert po._plain_dict(_spoof(dict), 4) is None
    assert po.record(_spoof(str), {"status": "pending"}) is False
    assert po.record("chat:abc123", _spoof(dict)) is False


def test_hostile_nested_fields_fail_closed():
    assert po.record("chat:abc123", {"status": "failed",
                     "error": _hostile(KeyboardInterrupt)}) is False
    assert po.record("chat:abc123", {"status": "persisted",
                     "episode_uuid": _hostile(SystemExit)}) is False
    assert po.record("chat:abc123", {"status": "failed",
                     "chunks": _hostile(_Custom)}) is False
    assert po.record("chat:abc123", {"status": "failed",
                     "chunks": {_hostile(RuntimeError): 1}}) is False
    assert po.get("chat:abc123", user_id=_hostile(KeyboardInterrupt)) is None


def test_new_persist_id_hostile_kind_is_value_error():
    with pytest.raises(ValueError) as caught:
        po.new_persist_id(_hostile(KeyboardInterrupt))
    assert SECRET not in str(caught.value)


def test_honest_controls_unchanged():
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    assert po._plain_bounded(MyStr("abc"), 10) == "abc"
    assert po._plain_dict(MyDict(a=1), 4) == {"a": 1}
    assert po.record("chat:abc123", {"status": "pending"},
                     user_id="velan") is True
    assert po.get("chat:abc123", user_id="velan")["status"] == "pending"
    assert po.new_persist_id("chat").startswith("chat:")
