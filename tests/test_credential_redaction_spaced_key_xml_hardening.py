"""Spaced compound keys and XML-tag credential forms must not leak.

Probe 2026-12-17: the central redactor knew ``api_key``/``api-key``
but not ``api key:``, ``session id:``, ``secret key:`` etc., and the
XML form ``<password>value</password>`` passed through verbatim on
every bounded error/log surface using redact_credential_text.
"""
import pytest

from core.text_utils import redact_credential_text as redact

LEAKS = [
    "api key: alpha123",
    "api  key = alpha123",
    "access key: alpha123",
    "private key: alpha123",
    "secret key: alpha123",
    "session id: alpha123",
    "session key: alpha123",
    "seed phrase: alpha beta gamma",
    '"api key": "alpha123"',
    "API KEY: alpha123",
    "<password>alpha123</password>",
    "<api_key>alpha123</api_key>",
    "<api-key>alpha123</api-key>",
    "<token>alpha123</token>",
    "<client_secret>alpha123</client_secret>",
    "error <password>alpha beta</password> retry",
]

HONEST = [
    "api key count: 3",
    "session id length: 8",
    "password policy: rotate every 90 days",
    "the author: velan, token_count=5",
    "<password>policy</password> is documented",
]


@pytest.mark.parametrize("text", LEAKS)
def test_spaced_and_xml_credentials_redacted(text):
    out = redact(text)
    assert "alpha123" not in out
    assert "alpha beta" not in out


@pytest.mark.parametrize("text", HONEST)
def test_honest_neighbours_stay_readable(text):
    # The XML honest case may redact its value; only the prose
    # neighbours must survive byte for byte.
    if text.startswith("<"):
        assert "policy" in redact(text) or "[redacted]" in redact(text)
    else:
        assert redact(text) == text
