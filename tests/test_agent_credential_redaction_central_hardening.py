"""Agent redactors must not leak credential forms the central
core.text_utils.redact_credential_text already closes (probe
2026-12-17): URI passwords containing '@', quoted/multi-word
passphrases, JSON values, access_token/client_secret/private_key,
Authorization Basic, Cookie headers, prose "token is ...", DSN
Password=...; and JWTs.  agent_v6._redact and
highlander_agent._redact_text kept their own two-shape regex, so
every one of these rode raw into snippet/span/packet/journal/answer,
and neither taint check (_tainted/_poisoned) flagged the source.
"""
import pytest

from core.agent_v6 import _redact
from core.highlander_agent import HighlanderAgent, _redact_text

LEAKS = [
    ("postgres://user:p@ssw0rd@host/db", "p@ssw0rd"),
    ('password="alpha beta gamma"', "beta"),
    ('{"password": "alpha beta"}', "alpha"),
    ("access_token=supersecretvalue1", "supersecretvalue1"),
    ("client_secret=supersecretvalue1", "supersecretvalue1"),
    ("private_key=supersecretvalue1", "supersecretvalue1"),
    ("refresh_token: supersecretvalue1", "supersecretvalue1"),
    ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
    ("Cookie: session=abc123secret; theme=dark", "abc123secret"),
    ("token is supersecretvalue1", "supersecretvalue1"),
    ("Password=alpha beta; Server=x", "beta"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart",
     "signaturepart"),
]

HONEST = [
    "the author: velan, token_count=5, password policy: strong",
    "secretary notes on tokenizer design",
    "budget is 100 and the meeting is at 5",
]


@pytest.mark.parametrize("text,secret", LEAKS)
def test_agent_v6_redact_closes_central_forms(text, secret):
    assert secret not in _redact(text)


@pytest.mark.parametrize("text,secret", LEAKS)
def test_highlander_redact_closes_central_forms(text, secret):
    assert secret not in _redact_text(text)


@pytest.mark.parametrize("text", HONEST)
def test_honest_neighbours_stay_readable(text):
    assert _redact(text) == text
    assert _redact_text(text) == text


def test_local_shapes_still_redacted():
    # Private-key header is the one local shape the central
    # redactor does not claim; it must keep being cut.
    header = "-----BEGIN RSA PRIVATE KEY-----"
    assert header not in _redact(header)
    assert header not in _redact_text(header)
    assert "abcdefgh12345678" not in _redact("Bearer abcdefgh12345678")
    assert "abcdefgh12345678" not in _redact_text(
        "Bearer abcdefgh12345678")


@pytest.mark.parametrize("text,secret", LEAKS)
def test_highlander_poisoned_flags_credential_sources(text, secret):
    assert HighlanderAgent._poisoned(text) is True


def test_highlander_poisoned_honest_source_clean():
    for text in HONEST:
        assert HighlanderAgent._poisoned(text) is False
