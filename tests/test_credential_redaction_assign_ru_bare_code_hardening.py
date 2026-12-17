"""Assignment separators, RU bare codes, gate/wifi families.

Probe 2026-12-17 (HOLES=27/50 twice): ``password += v``,
``password <- v``, ``password << v``, ``password >> v``,
``password is: v``, ``password was: v``, Russian ``пароль
равен v`` / ``пароль для входа v``, bare-space Russian digit
codes (``пин 1234``, ``код подтверждения 123456``, ``код
доступа 123456``, bare ``код 123456``), ``секретный ключ <v>``
/ bare ``ключ <v>``, gate/entry/lock/keypad codes and
wifi/wi-fi/network/wlan/hotspot keys all echoed whole while
``password: v`` was cut.  Fixed at the root in
core/text_utils.py: assignment/stream separators and
is/was/equals/равен in _CREDENTIAL_SEP, пароль-для-noun as a
phrase key, gate/wifi families in _CREDENTIAL_KEY and the
bare-space pattern, Russian labels in the short-digit pattern.
Honest neighbours (код ошибки 404, gate code policy, wifi key
length) stay readable.
"""
import pytest

from core.text_utils import redact_credential_text as redact

LEAKS = [
    "password += hunter2secret",
    "password <- hunter2secret",
    "password << hunter2secret",
    "password >> hunter2secret",
    "password is: hunter2secret",
    "password was: hunter2secret",
    "пароль равен hunter2secret",
    "пароль для входа hunter2secret",
    "пин 1234",
    "пин-код 1234",
    "код 123456",
    "код подтверждения 123456",
    "код доступа 123456",
    "секретный ключ abc123secret",
    "ключ abc123secret",
    "gate code 1234",
    "entry code 1234",
    "lock code 1234",
    "keypad code 1234",
    "wifi key abc123secret",
    "wi-fi key abc123secret",
    "network key abc123secret",
    "wlan key abc123secret",
    "hotspot key abc123secret",
    "gate code: 1234",
    "entry code: abc123secret",
    "lock code: 1234",
]

HONEST = [
    "password (expired)",
    "password [policy]",
    "код ошибки 404",
    "код страны DE",
    "gate code policy",
    "entry code expired",
    "wifi key length is 8",
    "пин-код истёк",
    "ключ доступа истёк",
    "секретный ключ не задан",
]


@pytest.mark.parametrize("text", LEAKS)
def test_assign_ru_bare_code_do_not_leak(text):
    out = redact(text)
    assert "hunter2secret" not in out
    assert "abc123secret" not in out
    assert "123456" not in out
    assert "1234" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize("text", HONEST)
def test_honest_neighbours_stay(text):
    assert redact(text) == text
