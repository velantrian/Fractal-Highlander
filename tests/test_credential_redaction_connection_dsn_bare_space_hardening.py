"""Credential redaction residual (2026-12-17): connection-string /
DSN / JWT labels, sms/email/whatsapp codes, subscription/ssh/gpg/
consumer/app/service keys, and the bare-space forms of the
signed-URL/OAuth families.  experience.redaction already treated
connection_string, dsn, subscription_key and jwt as secret keys;
the central core editor echoed them whole, as it did
"device code 123456" / "product key <v>" with no separator.
Probed twice identically: 30 holes / 32 forms (security_code
assignment was already cut, its XML form was not), honest
controls 12/12 clean.  A connection string / DSN value is
multi-token, so it runs to end of line like a passphrase.
Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "InventedValue1234567890abcdef"


@pytest.mark.parametrize(
    "text",
    [
        f"sms_code: 123456",
        f"email code: 123456",
        f"whatsapp_code={S}",
        f"phone_code={S}",
        f"connection_string=Server=db1;User Id=admin;Database=prod",
        f"connection string: Host=db1;Username=admin;Database=prod",
        f"dsn=host=db1 user=admin dbname=prod",
        f"dsn: {S}",
        f"db_dsn={S}",
        f"subscription_key: {S}",
        f"Ocp-Apim-Subscription-Key: {S}",
        f"jwt: {S}",
        f"ssh_key: {S}",
        f"gpg_key={S}",
        f"pgp_key: {S}",
        f"consumer_key: {S}",
        f"app_key: {S}",
        f"application_key={S}",
        f"service_key: {S}",
        f"device code 123456",
        f"mfa code 123456",
        f"pairing code {S}",
        f"sms code 123456",
        f"security code 1234",
        f"sms code 1234",
        f"pin 1234",
        f"otp 123456",
        f"product key {S}-1234",
        f"account key {S}",
        f"storage key {S}",
        f"subscription key {S}",
        f"code verifier {S}",
        f"client assertion {S}",
        f"jwt {S}",
        f"<security_code>{S}</security_code>",
        f"<connection_string>{S}</connection_string>",
        f"<dsn>{S}</dsn>",
        f"<subscription_key>{S}</subscription_key>",
        f"<sms_code>123456</sms_code>",
        f"<ssh_key>{S}</ssh_key>",
        f"<jwt>{S}</jwt>",
    ],
)
def test_connection_dsn_and_bare_space_material_is_cut(text):
    out = redact_credential_text(text)
    assert S not in out
    assert "123456" not in out
    assert "db1" not in out
    assert "admin" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize(
    "text",
    [
        "public_key: abc123",
        "code: 404",
        "email signature: John",
        "dsn count: 2",
        "connection string policy: strict",
        "jwt algorithm: RS256",
        "security code policy: strict",
        "ssh key fingerprint: SHA256:abc",
        "sms code expired yesterday",
        "device code policy: strict",
        "product key count: 3",
        "app key rotation: weekly",
        "error code 1234",
        "code 1234",
        "exit code 1234",
        "pin count: 3",
    ],
)
def test_honest_neighbours_stay(text):
    assert redact_credential_text(text) == text
