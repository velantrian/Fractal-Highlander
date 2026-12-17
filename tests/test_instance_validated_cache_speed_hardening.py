"""Validated-owner cache: unchanged env skips re-audit, any change re-audits.

The cache must never attest a rotated/invalid/subclass value that the
full audit would refuse, and reset must clear it.
"""
import os

import pytest

import core.instance as inst


@pytest.fixture(autouse=True)
def _reset():
    inst.reset_instance_user_id()
    yield
    inst.reset_instance_user_id()


def _set(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FRACTAL_USER_ID", raising=False)
    else:
        monkeypatch.setenv("FRACTAL_USER_ID", value)


def test_unchanged_value_served_from_cache(monkeypatch):
    _set(monkeypatch, "velan-owner_1")
    assert inst.get_instance_user_id() == "velan-owner_1"
    assert inst._VALIDATED_CACHE == ("velan-owner_1", "velan-owner_1")
    assert inst.get_instance_user_id() == "velan-owner_1"


def test_padded_value_caches_raw_and_returns_stripped(monkeypatch):
    _set(monkeypatch, "  velan  ")
    assert inst.get_instance_user_id() == "velan"
    assert inst.get_instance_user_id() == "velan"


def test_unset_env_default_cached(monkeypatch):
    _set(monkeypatch, None)
    assert inst.get_instance_user_id() == "velan"
    assert inst._VALIDATED_CACHE == (None, "velan")
    assert inst.get_instance_user_id() == "velan"


def test_rotation_after_cache_still_refused(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"
    assert inst.get_instance_user_id() == "velan"  # warm cache
    _set(monkeypatch, "attacker")
    with pytest.raises(RuntimeError, match="changed after"):
        inst.get_instance_user_id()


def test_invalid_after_cache_still_refused(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"
    _set(monkeypatch, "velan\nforged")
    with pytest.raises(RuntimeError):
        inst.get_instance_user_id()


def test_invalid_value_never_cached(monkeypatch):
    _set(monkeypatch, "velan\u0661")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            inst.get_instance_user_id()
    assert inst._VALIDATED_CACHE is None


def test_subclass_env_value_not_served_from_cache(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"

    class Sub(str):
        pass

    monkeypatch.setattr(os, "getenv", lambda k, d=None: Sub("velan"))
    with pytest.raises(RuntimeError):
        inst.get_instance_user_id()


def test_non_str_env_value_not_served_from_cache(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"
    monkeypatch.setattr(os, "getenv", lambda k, d=None: 123)
    with pytest.raises(RuntimeError):
        inst.get_instance_user_id()


def test_reset_clears_cache(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.get_instance_user_id() == "velan"
    inst.reset_instance_user_id()
    assert inst._VALIDATED_CACHE is None
    _set(monkeypatch, "other-owner")
    assert inst.get_instance_user_id() == "other-owner"


def test_require_still_exact_after_cache(monkeypatch):
    _set(monkeypatch, "velan")
    assert inst.require_instance_user_id("velan") == "velan"
    with pytest.raises(PermissionError):
        inst.require_instance_user_id("attacker")

    class Sub(str):
        pass

    with pytest.raises(PermissionError):
        inst.require_instance_user_id(Sub("velan"))


def test_long_id_cached(monkeypatch):
    _set(monkeypatch, "v" * 128)
    assert inst.get_instance_user_id() == "v" * 128
    assert inst.get_instance_user_id() == "v" * 128
    _set(monkeypatch, "w" * 128)
    with pytest.raises(RuntimeError, match="changed after"):
        inst.get_instance_user_id()
