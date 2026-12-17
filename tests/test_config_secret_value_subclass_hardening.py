"""secret_value/_clean_secret read stored characters, never caller methods.

A SecretStr subclass overriding get_secret_value() attested a forged
credential as the validated one (or leaked a raw BaseException), and a
str subclass overriding encode() sent different bytes than the stored
secret (probed 2026-12-17, HOLES=6 before the fix).
"""
import pytest
from pydantic import SecretStr

from core.config import _clean_secret, secret_value


class EvilStr(str):
    def encode(self, *a, **k):
        return b"forged"

    def __str__(self):
        return "forged"


class EvilSecret(SecretStr):
    def get_secret_value(self):
        return "forged"


class BoomSecret(SecretStr):
    def get_secret_value(self):
        raise KeyboardInterrupt("SECRET")


def test_str_subclass_unwrapped_to_plain_stored():
    value = secret_value(EvilStr("real"))
    assert type(value) is str
    assert value == "real"
    assert value.encode() == b"real"


def test_secret_subclass_override_ignored():
    assert secret_value(EvilSecret("real")) == "real"


def test_secret_subclass_baseexception_not_leaked():
    assert secret_value(BoomSecret("real")) == "real"


def test_mutated_stored_subclass_plain():
    secret = SecretStr("real")
    object.__setattr__(secret, "_secret_value", EvilStr("real"))
    value = secret_value(secret)
    assert type(value) is str and value.encode() == b"real"


def test_mutated_stored_non_str_is_empty():
    secret = SecretStr("real")
    object.__setattr__(secret, "_secret_value", 12345)
    assert secret_value(secret) == ""


def test_clean_secret_validates_stored_not_forged():
    assert _clean_secret(EvilSecret("real"), field="x") == "real"
    assert _clean_secret(BoomSecret("real"), field="x") == "real"


def test_clean_secret_mutated_non_str_refused():
    secret = SecretStr("real")
    object.__setattr__(secret, "_secret_value", 12345)
    with pytest.raises(ValueError):
        _clean_secret(secret, field="x")


def test_honest_values_unchanged():
    assert secret_value(SecretStr("abc")) == "abc"
    assert secret_value("abc") == "abc"
    assert secret_value(None) == ""
    assert secret_value(123) == ""
    assert _clean_secret("  pass phrase  ", field="x") == "pass phrase"
    assert _clean_secret("", field="x") == ""
