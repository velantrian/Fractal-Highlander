"""Separator twins, bare password hashes and provider shapes must not leak.

Probed 2026-12-16: 16 separator spellings (escaped, fullwidth, colon
look-alikes, hash-rocket/arrow), bare bcrypt/crypt hashes and six
provider key shapes passed redact_text verbatim; "password => <v>"
redacted only ">". Controls pin benign prose staying readable.
"""
import pytest

from experience.redaction import redact_text, redact_value

SECRET = "hunter2secret"


@pytest.mark.parametrize("text", [
    rf"password\u003d{SECRET}",
    rf"password\u003a {SECRET}",
    rf"pass\u0077ord\u003d{SECRET}",
    f"password\uff1d{SECRET}",
    f"\uff50\uff41\uff53\uff53\uff57\uff4f\uff52\uff44\uff1d{SECRET}",
    f"password\uff1a {SECRET}",
    f"password&#61;{SECRET}",
    f"password&#x3d;{SECRET}",
    f"password&equals;{SECRET}",
    f"password => {SECRET}",
    f"password -> {SECRET}",
    f"password\u02d0 {SECRET}",
    f"password\u2236 {SECRET}",
    f"password\u205a {SECRET}",
    f"api_key\uff1d{SECRET}",
    f"password\uff1a alpha {SECRET} gamma",
    f"cookie\uff1a a=b; session={SECRET}",
    f"note=password\uff1d{SECRET}",
    f"note=password -> {SECRET}",
    f"password -> alpha {SECRET}",
    f"seed phrase\uff1d alpha {SECRET}",
])
def test_separator_twins_redacted(text):
    assert SECRET not in redact_text(text)


@pytest.mark.parametrize("text", [
    "hash $2b$12$" + "a" * 53,
    "root:$6$rounds=5000$saltstring$"
    "stuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcd:19000:0:99999:7:::",
    "user:$1$salt$qJH7.N4xYta3aEG/dfqoZ0:19000",
    "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$"
    "RdescudvJCsgt3ub+b+dWRWJTmaaJObG",
    "dop_v1_" + "a1b2c3d4" * 8,
    "lin_api_" + "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv1Wx2Yz3",
    "sbp_" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",
    "dp.st.heroku." + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0",
    "hvs.CAESIJ" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0u1V2",
    "xapp-1-A0382RPQC69-1234567890123-" + "a" * 64,
])
def test_bare_hashes_and_provider_shapes_redacted(text):
    out = redact_text(text)
    for marker in ("$2b$12$", "$6$rounds", "$1$salt$", "$argon2id$",
                   "dop_v1_", "lin_api_", "sbp_", "dp.st.", "hvs.", "xapp-"):
        assert marker not in out


@pytest.mark.parametrize("text", [
    "token_count=450",
    "the password policy is strict",
    "basic understanding of things",
    "ratio 3:2 and time 12:30",
    "x => y in prose",
    "a := b in Go prose",
    "price $6 and label $2b stay",
    "sb_publishable_abc123 stays",
    "time 12\uff1a30 and ratio 3\uff1a2",
])
def test_benign_controls_stay_readable(text):
    assert redact_text(text) == text


def test_separator_twin_inside_value_container():
    out = redact_value({"note": f"password\uff1d{SECRET}"})
    assert SECRET not in out["note"]
