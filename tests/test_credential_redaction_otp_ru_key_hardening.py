"""One-time codes and Russian credential keys must not leak.

Probe 2026-12-17: the central redactor knew ``password``/``token``
but not ``otp:``, ``pin:``, ``verification code:`` and friends, and
Russian keys (``пароль:``, ``секрет:``, ``код подтверждения:``)
passed through verbatim -- only ``токен:`` was saved by the
homoglyph fold.  Every bounded error/log surface using
redact_credential_text echoed the code.
"""
import pytest

from core.text_utils import redact_credential_text as redact

LEAKS = [
    "otp: 123456",
    "OTP=123456",
    "otp is 123456",
    "totp: 123456",
    "pin: 4821",
    "PIN code: 4821",
    "verification code: 123456",
    "your verification code is 123456",
    "one-time code: 123456",
    "one time code: 123456",
    "2fa code: 123456",
    "2fa: 123456",
    "recovery code: ABCD-1234",
    "backup code: ABCD1234",
    "security code: 123",
    "auth code: 123456",
    "cvv: 123",
    "cvc: 123",
    "<otp>123456</otp>",
    "<pin>4821</pin>",
    "пароль: alpha123",
    "пароль: alpha beta gamma",
    "секрет: alpha123",
    "секретный ключ: alpha123",
    "ключ доступа: alpha123",
    "код подтверждения: 123456",
    "одноразовый код: 123456",
    "пин-код: 4821",
    "код доступа: 123456",
]

HONEST = [
    "otp count: 3",
    "pin length: 4",
    "verification code policy: strict",
    "pinboard: notes",
    "otp_status: ok",
    "the author: velan, token_count=5",
]


@pytest.mark.parametrize("text", LEAKS)
def test_otp_and_ru_credentials_redacted(text):
    out = redact(text)
    for secret in ("123456", "4821", "ABCD", "alpha123", "alpha beta"):
        assert secret not in out


@pytest.mark.parametrize("text", HONEST)
def test_honest_neighbours_stay_readable(text):
    assert redact(text) == text
