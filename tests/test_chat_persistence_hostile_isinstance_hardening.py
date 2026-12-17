"""Hostile __class__ must not escape through chat_persistence isinstance sites.

Probe 2026-12-17: HOLES=22/28 -- a __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped verbatim
via _require_id, _require_hash, _stored_records and _field, and a
__class__=str/list/tuple/dict spoof crashed base-class reads with raw
TypeError/AttributeError. Real-type classification closes it; honest
subclasses still pass.
"""
import asyncio

import pytest

from core.chat_persistence import (
    _field, _records, _require_hash, _require_id, finalize_chat_episode,
)

SECRET = "hostile-class-secret-marker"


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


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_require_id_and_hash_hostile_class(exc_type):
    with pytest.raises(ValueError) as caught:
        _require_id(_hostile(exc_type), "user_id")
    assert SECRET not in str(caught.value)
    with pytest.raises(ValueError) as caught:
        _require_hash(_hostile(exc_type), "hash")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, list, tuple, dict])
def test_require_id_and_hash_class_spoof(cls):
    with pytest.raises(ValueError):
        _require_id(_spoof(cls), "user_id")
    with pytest.raises(ValueError):
        _require_hash(_spoof(cls), "hash")


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_records_and_field_hostile_class(exc_type):
    with pytest.raises(RuntimeError) as caught:
        _records(_Result(_hostile(exc_type)), 1)
    assert SECRET not in str(caught.value)
    with pytest.raises(RuntimeError) as caught:
        _field(_hostile(exc_type), "uuid")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, list, tuple, dict])
def test_records_and_field_class_spoof(cls):
    with pytest.raises(RuntimeError):
        _records(_Result(_spoof(cls)), 1)
    with pytest.raises(RuntimeError):
        _field(_spoof(cls), "uuid")


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_finalize_metadata_hostile_class(exc_type):
    with pytest.raises(ValueError) as caught:
        asyncio.run(finalize_chat_episode(
            None, episode_uuid="ep-1", user_id="user-1", group_id="g-1",
            expected_state=(0, False), metadata=_hostile(exc_type)))
    assert SECRET not in str(caught.value)


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    class MyDict(dict):
        pass

    assert _require_id(MyStr("user-1"), "user_id") == "user-1"
    assert _require_hash(MyStr("a" * 64), "hash") == "a" * 64
    assert _records(_Result(MyList([{"uuid": "u1"}])), 1) == [{"uuid": "u1"}]
    assert _records(_Result(({"uuid": "u2"},)), 1) == [{"uuid": "u2"}]
    assert _field(MyDict(uuid="u3"), "uuid") == "u3"
