"""Credential redaction pass/seed/key-family residual (2026-12-17).

Probe (twice, identical) of the central redact_credential_text:
bare pass/db_pass, seed/mnemonic/recovery phrase, bare
session/sid, qualified *_key (signing/encryption/master/hmac/
shared/deploy/license/pre-shared), *_code (access/unlock/login/
reset/activation/invite), psk, security_answer, reset_link and
encoded separators (password%3Dv, password&#61;v, password\\u003dv)
all echoed whole.  experience.redaction already treats
session/sid as secret; the central bounded-error redactor now
aligns.  Boundary guards keep compass/bypass/passage/passport,
linseed, obsession, monkey, keyboard and *_count neighbours
honest.  Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "hunter2xvalue"
V = "abcdef123456value"


@pytest.mark.parametrize(
    "text",
    [
        f"pass: {S}",
        f"db_pass={S}",
        f"smtp_pass: {S}",
        f"dbPass={S}",
        f"seed: alpha bravo {S}",
        f"mnemonic: alpha bravo {S}",
        f"mnemonic phrase: alpha bravo {S}",
        f"recovery phrase: alpha bravo {S}",
        f"wallet seed: alpha bravo {S}",
        f"private_seed: {V}",
        f"session: {V}",
        f"sid: {V}",
        f"signing_key: {V}",
        f"encryption_key: {V}",
        f"master_key: {V}",
        f"hmac_key: {V}",
        f"shared_key: {V}",
        f"deploy_key: {V}",
        f"license_key: {V}",
        f"key: {V}",
        f"access_code: {V}",
        f"unlock_code: {V}",
        f"login_code: {V}",
        f"reset_code: {V}",
        f"activation_code: {V}",
        f"invite_code: {V}",
        f"psk: {S}",
        f"wpa_psk={S}",
        f"pre_shared_key: {S}",
        f"security_answer: {S}",
        f"password%3D{S}",
        f"password%3A{S}",
        f"password&#61;{S}",
        f"password&#58;{S}",
        r"password\u003d" + S,
        r"password\x3d" + S,
        f"token%3D{V}",
        f"reset_link: https://example.test/reset/{V}",
        f"<pass>{S}</pass>",
        f"<seed>alpha {S}</seed>",
        f"<session>{V}</session>",
        f"<signing_key>{V}</signing_key>",
    ],
)
def test_pass_seed_key_family_forms_redacted(text):
    out = redact_credential_text(text)
    assert S not in out
    assert V not in out
    assert "alpha bravo" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize(
    "text",
    [
        "passage: north",
        "passport: X1234567",
        "compass: north by northwest",
        "bypass: open",
        "monkey: george",
        "keyboard: qwerty",
        "code_review: approved",
        "password policy: strong",
        "obsession: music",
        "linseed: oil",
        "seed_count: 42",
        "session_count: 3",
        "access_code_count: 3",
        "token_count=5",
        "token_count%3D5",
        "author: velan",
        "passes: 3",
        "key_count: 5",
        "secretary: Anna",
        "<compass>north</compass>",
        "consider: this",
    ],
)
def test_honest_neighbours_stay_readable(text):
    assert redact_credential_text(text) == text
