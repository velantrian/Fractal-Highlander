"""Experience redaction hostile __class__/__str__ hardening.

isinstance consults __class__; a property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException with a
secret escaped verbatim through safe_type_name, redact_text, _key_text
and _redact_value, and a hostile __str__ leaked through _key_text
(2026-12-17 probe: 29/32 leaked). A __class__ spoof of bytes also
reached hostile __bytes__ via bytes(value). Sync pure classification,
no await point: a forged BaseException is "not that type" / an
unprintable key, fail closed, never a leak through the redactor.
Same mirror as core/read_receipts.
"""

import pytest

from experience.redaction import redact_text, redact_value, safe_type_name

SECRET = "SECRET-LEAK-0716"


class _CustomBase(BaseException):
    pass


_EXC_TYPES = [RuntimeError, KeyboardInterrupt, SystemExit, _CustomBase]


def _evil_class(exc_type):
    class Evil:
        @property
        def __class__(self):
            raise exc_type(SECRET)

        def __hash__(self):
            return 12345

    return Evil()


def _evil_str(exc_type):
    class EvilStr:
        def __str__(self):
            raise exc_type(SECRET)

        def __hash__(self):
            return 54321

    return EvilStr()


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_safe_type_name_hostile_class(exc_type):
    assert safe_type_name(_evil_class(exc_type)) == "Evil"


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_redact_text_hostile_class_honest_type_error(exc_type):
    with pytest.raises(TypeError) as caught:
        redact_text(_evil_class(exc_type))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_redact_value_hostile_class_no_leak(exc_type):
    result = redact_value([_evil_class(exc_type)])
    assert SECRET not in repr(result)


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_redact_value_hostile_key_class_fails_closed(exc_type):
    assert redact_value("v", key=_evil_class(exc_type)) == "[REDACTED]" or \
        SECRET not in repr(redact_value({_evil_class(exc_type): "v"}))


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_redact_value_hostile_str_key_fails_closed(exc_type):
    assert redact_value("v", key=_evil_str(exc_type)) == "[REDACTED]"
    assert redact_value({_evil_str(exc_type): "v"}) == {
        "[UNPRINTABLE_KEY]": "[REDACTED]"
    }


@pytest.mark.parametrize(
    "target", [dict, list, tuple, set, frozenset, bytes, bytearray, str,
               float, int]
)
def test_class_spoof_fails_closed(target):
    class Spoof:
        @property
        def __class__(self):
            return target

        def __bytes__(self):
            raise KeyboardInterrupt(SECRET)

        def __hash__(self):
            return 7

    result = redact_value(Spoof())
    assert SECRET not in repr(result)


def test_normal_values_preserved():
    class B(bytes):
        pass

    assert redact_value({"ok": [1, 2.5, B(b"hi"), bytearray(b"yo")]}) == {
        "ok": [1, 2.5, b"hi", b"yo"]
    }
    assert redact_value({"api_key": "x123"}) == {"api_key": "[REDACTED]"}
    assert safe_type_name(3) == "int"
