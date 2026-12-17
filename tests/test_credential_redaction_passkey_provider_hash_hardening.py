"""Credential redaction residual (2026-12-17): concatenated
passkey/otpcode/authkey keys, provider shapes and bare password
hashes the experience policy already cuts but the central core
editor echoed whole.  Probed twice identically (42 forms, 9 leaks;
then 13 provider/hash shapes, 13 leaks).  Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "Alpha123SecretValue"


@pytest.mark.parametrize(
    "text",
    [
        f"passkey: {S}",
        f"passkey={S}",
        f"passkey {S}",
        f"<passkey>{S}</passkey>",
        "otpcode: 123456",
        "totpcode: 123456",
        f"authkey: {S}",
        f"secretkey {S}",
        "gsk_" + "A" * 24,
        "r8_" + "A" * 24,
        "pplx-" + "A" * 24,
        "dop_v1_" + "a" * 64,
        "lin_api_" + "A" * 36,
        "sbp_" + "a" * 40,
        "xapp-1-A0123456789-1234567890123-" + "a" * 32,
        "AGE-SECRET-KEY-1" + "A" * 58,
        "npm_" + "A" * 36,
        "pypi-" + "A" * 24,
        "$2b$12$" + "A" * 53,
        "$6$rounds=5000$saltstring$" + "A" * 43,
        "$y$j9T$salt$hashvalue",
        "$argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA",
        "hash: $2b$12$" + "A" * 53,
    ],
)
def test_credential_material_is_cut(text):
    out = redact_credential_text(text)
    assert S not in out
    assert "123456" not in out
    assert "A" * 20 not in out
    assert "a" * 20 not in out
    assert "$argon2id$" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize(
    "text",
    [
        "passkey policy: required",
        "secretkey count: 2",
        "otpcode count: 2",
        "monkey: banana",
        "keyboard: qwerty",
        "hash count: 3",
        "price $6 total",
        "age1" + "a" * 58,
        "sb_publishable_" + "A" * 24,
        "passage: text",
    ],
)
def test_honest_neighbours_stay(text):
    assert redact_credential_text(text) == text
