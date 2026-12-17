"""Punctuation/dash/word separators and bare qualified keys.

Probe 2026-12-17: the central redactor cut ``password: v``,
``password=v``, ``password is v`` and bare-space ``password v123``,
but ``password|v123``, ``password;v123``, ``password, v123``,
``password - v123``, ``password — v123``, ``password was v123`` and
Russian ``пароль это v123`` echoed whole.  Bare-space qualified
forms the separator form already knew (``api key v123``,
``session id v123``, ``signing key v123``, ``recovery code 123456``)
also echoed.  Only credential-shaped values are cut, so honest
prose neighbours stay readable.
"""
import pytest

from core.text_utils import redact_credential_text as redact

LEAKS = [
    "password|hunter2secret",
    "password;hunter2secret",
    "password,hunter2secret",
    "password, hunter2secret",
    "password/hunter2secret",
    "password\\hunter2secret",
    "password~hunter2secret",
    "password#hunter2secret",
    "password@hunter2secret",
    "password | hunter2secret",
    "password ; hunter2secret",
    "password - hunter2secret",
    "password – hunter2secret",
    "password — hunter2secret",
    "password was hunter2secret",
    "password equals hunter2secret",
    "пароль — hunter2secret",
    "пароль это hunter2secret",
    "секрет это abc123secret",
    "token|abc123secret",
    "otp|123456",
    "otp;123456",
    "pin,4821",
    "api key abc123secret",
    "x-api-key abc123secret",
    "access key abc123secret",
    "auth key abc123secret",
    "signing key abc123secret",
    "master key abc123secret",
    "encryption key abc123secret",
    "session id abc123secret",
    "session key abc123secret",
    "recovery code 123456",
    "backup code 123456",
]

HONEST = [
    "password, token and secret are required",
    "password; token; secret",
    "password - policy",
    "password — expired",
    "password | count: 3",
    "password, please reset it",
    "the password, however, expired",
    "api key policy is strict",
    "session id length is 8",
    "recovery code expired yesterday",
    "public key abc123value is published",
]


@pytest.mark.parametrize("text", LEAKS)
def test_punct_sep_and_bare_qualified_do_not_leak(text):
    out = redact(text)
    assert "hunter2secret" not in out
    assert "abc123secret" not in out
    assert "123456" not in out
    assert "4821" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize("text", HONEST)
def test_honest_neighbours_stay(text):
    assert redact(text) == text
