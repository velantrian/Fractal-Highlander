"""Hardening: hostile __class__ vs identity label/record/driver gates.

isinstance(value, str) in _plain, isinstance(record, dict) in
_record_field and isinstance(exc, ...) in _driver_sync consulted
__class__, so a hostile property raising KeyboardInterrupt/SystemExit/
custom BaseException escaped verbatim with its secret through the
public ensure_user_identity_entity labels, the driver-record read and
the very sanitiser meant to contain driver errors; __class__=str/dict
spoofs crashed raw in str.__len__/dict.get (probe HOLES=22/26 x2,
2026-12-17). Classification is by real type now; honest str/dict
subclasses still read through the base class.
"""
import asyncio

import pytest

from core import identity

SECRET = "SECRET-identity-probe"
EXCS = [KeyboardInterrupt, SystemExit, RuntimeError]


class _Custom(BaseException):
    pass


EXCS.append(_Custom)


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        __class__ = cls
    return S()


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("field", ["user_id", "person_name", "group_id"])
def test_public_label_hostile_class_clean_value_error(exc, field):
    kwargs = dict(user_id="velan", person_name="Velan", group_id="personal")
    kwargs[field] = _hostile(exc)
    with pytest.raises(ValueError) as caught:
        asyncio.run(identity.ensure_user_identity_entity(**kwargs))
    assert SECRET not in str(caught.value)


def test_public_label_spoofed_str_clean_value_error():
    with pytest.raises(ValueError):
        asyncio.run(identity.ensure_user_identity_entity(
            _spoof(str), "Velan", group_id="personal"))


@pytest.mark.parametrize("exc", EXCS)
def test_record_field_hostile_class_is_no_getter(exc):
    assert identity._record_field(_hostile(exc), "uuid") is None


def test_record_field_spoofed_dict_is_no_getter():
    assert identity._record_field(_spoof(dict), "uuid") is None


@pytest.mark.parametrize("exc", EXCS)
def test_driver_sync_hostile_class_still_sanitised(exc):
    class EvilExc(RuntimeError):
        @property
        def __class__(self):
            raise exc(SECRET)

    def raise_evil():
        raise EvilExc("driver detail")

    with pytest.raises(identity._SanitisedDriverError) as caught:
        identity._driver_sync(raise_evil)
    assert SECRET not in str(caught.value)


def test_honest_controls_unchanged():
    class HonestStr(str):
        pass

    class HonestDict(dict):
        def get(self, key, default=None):
            return "forged"

    assert identity._clean_label(HonestStr(" velan "), "user_id") == "velan"
    assert identity._clean_label("Velan", "person_name") == "Velan"
    # Dict subclass read through the base class, forged get ignored.
    assert identity._record_field(HonestDict(uuid="u1"), "uuid") == "u1"
    assert identity._record_field({"uuid": "u2"}, "uuid") == "u2"
    with pytest.raises(identity._SanitisedDriverError, match="boom"):
        identity._driver_sync(
            lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    # Timeout/Cancelled keep the type-only sanitised arm.
    with pytest.raises(identity._SanitisedDriverError):
        identity._driver_sync(
            lambda: (_ for _ in ()).throw(TimeoutError(SECRET)))
