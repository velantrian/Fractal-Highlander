"""Credential redaction residual (2026-12-17): signed-URL / OAuth
/ Azure forms.  The central core editor echoed whole the OAuth
callback "?code=", PKCE code_verifier, client_assertion,
X-Amz/X-Goog-Signature, query sig/signature, Azure AccountKey /
SharedAccessSignature, presigned/signed_url, device/confirmation/
mfa/pairing code and product/activation/account/storage key.
Probed twice identically: 24 holes / 25 forms, honest controls
11/11 clean.  Bare prose "code: 404" and "email signature: ..."
stay readable -- query names are cut only in query position.
Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "InventedValue1234567890abcdef"


@pytest.mark.parametrize(
    "text",
    [
        f"https://app.example/callback?code={S}&state=xyz",
        f"grant_type=authorization_code&code={S}",
        f"code_verifier={S}",
        f"code_verifier: {S}",
        f'"code_verifier": "{S}"',
        f"<code_verifier>{S}</code_verifier>",
        f"client_assertion={S}",
        f"client_assertion: {S}",
        f"https://store.example/file?X-Amz-Signature={S}",
        f"https://store.example/file?X-Goog-Signature={S}",
        f"https://store.example/file?sig={S}&se=2026-12-17",
        f"https://store.example/file?signature={S}",
        f"X-Amz-Signature: {S}",
        f"SharedAccessSignature={S}",
        f"AccountKey={S}",
        f"DefaultEndpointsProtocol=https;AccountName=demo;AccountKey={S}",
        f"presigned_url=https://store.example/file?sig={S}",
        f"signed_url: https://store.example/file?signature={S}",
        f"device_code={S}",
        f"confirmation_code={S}",
        f"mfa_code={S}",
        f"pairing_code={S}",
        f"user_code={S}",
        f"product_key={S}",
        f"activation_key={S}",
        f"registration_key={S}",
        f"serial_key={S}",
        f"account_key={S}",
        f"storage_key={S}",
        f"<device_code>{S}</device_code>",
        f"<account_key>{S}</account_key>",
    ],
)
def test_signed_url_oauth_material_is_cut(text):
    out = redact_credential_text(text)
    assert S not in out
    assert "[redacted]" in out


def test_query_neighbours_survive():
    out = redact_credential_text(
        f"https://app.example/callback?code={S}&state=xyz")
    assert out.endswith("?code=[redacted]&state=xyz")


@pytest.mark.parametrize(
    "text",
    [
        "code: 404",
        "error code: not_found",
        "https://app.example/list?page=2&sort=code",
        "signature policy: strict",
        "email signature: best regards",
        "code_challenge: abc123challenge",
        "public_key: ssh-rsa AAAAB3invented",
        "product name: Highlander",
        "account name: demo",
        "device name: laptop",
        "confirmation status: pending",
    ],
)
def test_honest_neighbours_stay(text):
    assert redact_credential_text(text) == text
