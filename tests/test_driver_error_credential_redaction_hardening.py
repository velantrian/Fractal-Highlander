"""Driver-error echoes must never carry credential material.

Probed 2026-12-17: the two-regex redaction copy in erasure_scope,
identity and migrations leaked 17 of 20 credential spellings (quoted
or multi-word passphrases cut only at the first word, prefixed keys
missed by the \\b anchor, auth headers, homoglyph/fullwidth keys,
bare provider/JWT shapes, "@" inside a URL password).  All three
surfaces now share core.text_utils.redact_credential_text.
"""
import pytest

from core.erasure_scope import _driver_error as erasure_error
from core.identity import _driver_error as identity_error
from core.migrations import _echo
from core.text_utils import redact_credential_text

SECRET = "SECRETVALUE123"
LEAKS = [
    "bolt://neo4j:p@ssw0rd@host:7687 failed",
    'password="alpha beta gamma" denied',
    "password: alpha beta gamma denied",
    '{"password": "alpha beta"} denied',
    f"access_token={SECRET} denied",
    f"client_secret={SECRET} denied",
    f"private_key={SECRET} denied",
    f"Authorization: Bearer {SECRET} denied",
    "Authorization: Basic dXNlcjpwYXNz denied",
    f"api_key\uff1a{SECRET} denied",          # fullwidth colon
    f"p\u0430ssword={SECRET} denied",          # Cyrillic а homoglyph
    f"password\u200b={SECRET} denied",         # zero-width split key
    "sk-proj-SECRETVALUE123456789 denied",
    f"token is {SECRET} denied",
    "pwd='alpha beta' denied",
    "Server=host;Password=alpha beta;Database=x denied",
    f"cookie: session={SECRET}; theme=dark denied",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart denied",
    f"Bearer {SECRET} denied",
    f"db_password => {SECRET} denied",
]
MARKERS = [SECRET, "alpha", "beta", "gamma", "ssw0rd",
           "dXNlcjpwYXNz", "signaturepart", "SECRETVALUE123456789"]


@pytest.mark.parametrize("text", LEAKS)
def test_credential_spellings_redacted(text):
    out = redact_credential_text(text)
    assert "[redacted]" in out
    for marker in MARKERS:
        assert marker not in out


@pytest.mark.parametrize("text", LEAKS)
def test_all_driver_surfaces_redact(text):
    for out in (str(erasure_error(Exception(text))),
                str(identity_error(Exception(text))),
                _echo(text)):
        for marker in MARKERS:
            assert marker not in out


@pytest.mark.parametrize("text", [
    "author: Velan wrote the note",
    "token_count=450 rows scanned",
    "password policy: rotate every 90 days",
    "connection refused by host db-1:7687",
    "https://example.com/docs/page not found",
    "secretary: meeting moved",
])
def test_honest_neighbours_survive(text):
    assert redact_credential_text(text) == text


def test_label_survives_for_diagnosis():
    out = redact_credential_text("bolt://neo4j:p@ss@host password: alpha beta")
    assert out.startswith("bolt://[redacted]@host password: [redacted]")
