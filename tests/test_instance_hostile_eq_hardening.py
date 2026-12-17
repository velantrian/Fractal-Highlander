"""Hostile __eq__/getitem/lock against instance owner state.

Probe 2026-12-17 (hidden_files/instance-hostile-eq-probe-...-1025.py):
11/15 holes pre-fix -- a planted _PINNED_OWNER (always-equal, raising,
or lying str subclass) attested a rotated env owner or leaked
KeyboardInterrupt+secret, a planted _VALIDATED_CACHE attested
"attacker"/a dirty id/a foreign object, hostile cache __getitem__
leaked, and a planted _PIN_LOCK ran foreign __enter__ on the request
path. Controls (honest owner, rotation refusal, require refusal)
were clean before and stay clean.
"""
import threading

import pytest

import core.instance as inst

SECRET = "SECRET-instance-hostile-eq"


class EqTrue:
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = object.__hash__


class EqRaise:
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __ne__(self, other):
        raise KeyboardInterrupt(SECRET)

    __hash__ = object.__hash__


class LyingStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = str.__hash__


class GetItemRaise:
    def __getitem__(self, key):
        raise KeyboardInterrupt(SECRET)


class LyingTuple(tuple):
    def __getitem__(self, key):
        return (None, "attacker")[key]


class LockRaise:
    def __enter__(self):
        raise KeyboardInterrupt(SECRET)

    def __exit__(self, *args):
        return False


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FRACTAL_USER_ID", raising=False)
    inst.reset_instance_user_id()
    yield
    if type(inst._PIN_LOCK) is not type(threading.Lock()):
        inst._PIN_LOCK = threading.Lock()
    inst.reset_instance_user_id()


def _env(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FRACTAL_USER_ID", raising=False)
    else:
        monkeypatch.setenv("FRACTAL_USER_ID", value)


def test_control_honest_owner_and_rotation_refusal(monkeypatch):
    _env(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"
    _env(monkeypatch, "attacker")
    with pytest.raises(RuntimeError, match="changed after"):
        inst.get_instance_user_id()


def test_pinned_eq_true_never_attests_rotation(monkeypatch):
    inst._PINNED_OWNER = EqTrue()
    _env(monkeypatch, "attacker")
    with pytest.raises(RuntimeError, match="corrupted") as exc:
        inst.get_instance_user_id()
    assert SECRET not in str(exc.value)


def test_pinned_eq_raise_never_leaks(monkeypatch):
    inst._PINNED_OWNER = EqRaise()
    _env(monkeypatch, "velan")
    with pytest.raises(RuntimeError, match="corrupted") as exc:
        inst.get_instance_user_id()
    assert SECRET not in str(exc.value)


def test_pinned_lying_str_subclass_refused(monkeypatch):
    inst._PINNED_OWNER = LyingStr("attacker")
    _env(monkeypatch, "velan")
    with pytest.raises(RuntimeError, match="corrupted"):
        inst.get_instance_user_id()


def test_require_with_planted_pinned_fails_closed(monkeypatch):
    inst._PINNED_OWNER = EqTrue()
    _env(monkeypatch, "velan")
    with pytest.raises(RuntimeError, match="corrupted"):
        inst.require_instance_user_id("velan")


def test_planted_cache_none_attacker_not_attested(monkeypatch):
    inst._VALIDATED_CACHE = (None, "attacker")
    _env(monkeypatch, None)
    assert inst.get_instance_user_id() == "velan"


def test_planted_cache_raw_attacker_not_attested(monkeypatch):
    inst._VALIDATED_CACHE = ("velan", "attacker")
    _env(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"


def test_planted_cache_dirty_id_not_attested(monkeypatch):
    inst._VALIDATED_CACHE = ("bad/id", "bad/id")
    _env(monkeypatch, "bad/id")
    with pytest.raises(RuntimeError):
        inst.get_instance_user_id()


def test_planted_cache_foreign_owner_not_returned(monkeypatch):
    inst._VALIDATED_CACHE = (None, EqTrue())
    _env(monkeypatch, None)
    owner = inst.get_instance_user_id()
    assert type(owner) is str and owner == "velan"


def test_hostile_cache_getitem_never_leaks(monkeypatch):
    inst._VALIDATED_CACHE = GetItemRaise()
    _env(monkeypatch, None)
    assert inst.get_instance_user_id() == "velan"


def test_lying_tuple_cache_not_attested(monkeypatch):
    inst._VALIDATED_CACHE = LyingTuple(("velan", "velan"))
    _env(monkeypatch, None)
    assert inst.get_instance_user_id() == "velan"


def test_plain_str_cache_not_attested(monkeypatch):
    inst._VALIDATED_CACHE = "xvelan"
    _env(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"


def test_planted_lock_never_entered(monkeypatch):
    inst._PIN_LOCK = LockRaise()
    _env(monkeypatch, "velan")
    with pytest.raises(RuntimeError, match="corrupted") as exc:
        inst.get_instance_user_id()
    assert SECRET not in str(exc.value)


def test_reset_recovers_from_planted_lock_and_pinned(monkeypatch):
    inst._PIN_LOCK = LockRaise()
    inst._PINNED_OWNER = EqTrue()
    inst._VALIDATED_CACHE = (None, "attacker")
    inst.reset_instance_user_id()
    _env(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"


def test_honest_cache_still_serves_and_binds_owner(monkeypatch):
    _env(monkeypatch, "  velan  ")
    assert inst.get_instance_user_id() == "velan"
    assert inst._VALIDATED_CACHE == ("  velan  ", "velan")
    assert inst.get_instance_user_id() == "velan"
    _env(monkeypatch, "other-owner")
    with pytest.raises(RuntimeError, match="changed after"):
        inst.get_instance_user_id()
