"""Hostile __class__ must not escape dedupe_entities isinstance sites."""
import asyncio

import pytest

from queries import dedupe_entities as de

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
def test_validated_entity_hostile_class(exc):
    with pytest.raises(ValueError) as ei:
        de._validated_entity(_hostile(exc))
    assert SECRET not in str(ei.value)


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_record_get_hostile_class(exc):
    with pytest.raises(TypeError) as ei:
        de._record_get(_hostile(exc), "uuid")
    assert SECRET not in str(ei.value)


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_main_dry_run_hostile_class(exc):
    with pytest.raises(TypeError) as ei:
        asyncio.run(de.main(dry_run=_hostile(exc)))
    assert SECRET not in str(ei.value)


def test_spoofs_attest_nothing():
    with pytest.raises(ValueError):
        de._validated_entity(_spoof(dict))
    with pytest.raises(TypeError):
        de._record_get(_spoof(dict), "uuid")
    with pytest.raises(TypeError):
        asyncio.run(de.main(dry_run=_spoof(bool)))


def test_record_get_hostile_getitem():
    class Evil:
        def __getitem__(self, key):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(TypeError) as ei:
        de._record_get(Evil(), "uuid")
    assert SECRET not in str(ei.value)


def test_honest_subclasses_still_pass():
    class MyDict(dict):
        pass
    out = de._validated_entity(MyDict(
        uuid="u1", name="A", normalized_name="a", group_id="g1"))
    assert out["uuid"] == "u1"
    assert de._record_get(MyDict(uuid="u1"), "uuid") == "u1"
