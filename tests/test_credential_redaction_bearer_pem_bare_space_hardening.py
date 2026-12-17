"""Credential redaction residual (2026-12-17): bearer assignment,
PEM private-key block, Russian bare ключ:, bare-space values.

Probed twice identically against core.text_utils
redact_credential_text: "bearer: <v>" echoed whole (bare
"Bearer <v>" was already cut), a PEM PRIVATE KEY block echoed
whole (the experience policy already cuts it, the central core
editor lagged), "ключ: <v>" echoed next to closed
"ключ доступа:", and bare-space "password alpha123 beta" echoed.
Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "abcdefghijklmnop123456"


@pytest.mark.parametrize(
    "text",
    [
        f"bearer: {S}",
        f"bearer={S}",
        f"Bearer: {S}",
        f"-----BEGIN PRIVATE KEY----- {S} -----END PRIVATE KEY-----",
        f"-----BEGIN RSA PRIVATE KEY-----\n{S}\n"
        "-----END RSA PRIVATE KEY-----",
        f"-----BEGIN PGP PRIVATE KEY BLOCK-----\n{S}\n"
        "-----END PGP PRIVATE KEY BLOCK-----",
        f"-----BEGIN OPENSSH PRIVATE KEY-----\n{S} truncated",
        f"ключ: {S}",
        f"ключ={S}",
        "password alpha123 beta gamma",
        "token alpha123 beta",
        "secret alpha123 beta",
        "пароль альфа123 бета",
        "passwd alpha.123 beta",
    ],
)
def test_residual_forms_are_cut(text):
    assert S not in redact_credential_text(text)
    assert "alpha123" not in redact_credential_text(text)
    assert "альфа123" not in redact_credential_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "password policy: strong",
        "password mismatch for user velan",
        "password expired yesterday",
        "token count is 42",
        "token_count=42",
        "secretary: anna",
        "author: velan",
        "monkey: banana",
        "keyboard: qwerty",
        "ключевой: значение",
        f"-----BEGIN CERTIFICATE----- {S} "
        "-----END CERTIFICATE-----",
    ],
)
def test_honest_neighbours_survive(text):
    assert redact_credential_text(text) == text


def test_pem_label_and_tail_survive():
    out = redact_credential_text(
        f"-----BEGIN PRIVATE KEY-----\n{S}\n"
        "-----END PRIVATE KEY----- tail")
    assert out.startswith("-----BEGIN PRIVATE KEY-----")
    assert out.endswith("tail")
    assert S not in out
