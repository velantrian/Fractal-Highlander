"""rate_limit _safe_log via the central credential redactor.

Probe 2026-12-17: the local keyword regex in _safe_log leaked URI
passwords (plain and with "@" inside), quoted/multi-word
passphrases (only the first word cut), JSON values, client_secret /
private_key / pwd / passphrase / credential, fullwidth-colon and
Cyrillic-homoglyph keys, multi-cookie tails and DSN tails, and
over-redacted honest neighbours "secretary:" / "token_count:".
The central redact_credential_text (already serving erasure /
identity / migrations / agent_v6 / highlander_agent) closes all of
these; the local pattern remains only for standalone shapes it
bounds more strictly (short JWT segments).
"""
import pytest

from core.rate_limit_retry import _safe_log


@pytest.mark.parametrize("payload,secret", [
    ("postgres://user:plainpass@host/db", "plainpass"),
    ("postgres://user:p@ssw0rd@host/db", "ssw0rd"),
    ('password="alpha beta gamma"', "beta"),
    ("password: alpha beta gamma", "beta"),
    ('{"password": "alpha beta"}', "beta"),
    ('{"api_key": "alpha beta"}', "beta"),
    ("client_secret=alpha", "alpha"),
    ("private_key=alpha", "alpha"),
    ("pwd=alpha beta", "beta"),
    ("passphrase: alpha beta", "beta"),
    ("credential=alpha", "alpha"),
    ("password\uff1aalpha beta", "beta"),
    ("p\u0430ssword=alpha beta", "beta"),
    ("pass\u200bword=alpha beta", "beta"),
    ("Cookie: session=abc123; theme=darksecret", "darksecret"),
    ("Password=alpha beta;Server=host", "beta"),
    ("Authorization: Basic dXNlcjpwYXNz extra", "extra"),
    ("x-custom-auth: credvalue", "credvalue"),
    ("auth: credvalue", "credvalue"),
    ("password is hunter2secret", "hunter2secret"),
    # Short JWT: central bounds segments at 8+, local pass keeps it.
    ("jwt eyJh.eyJi.c", "eyJh"),
    ("key sk-0123456789abcdef", "sk-0123"),
    ("Bearer abcdefghij123456", "abcdefghij"),
])
def test_safe_log_redacts_central_forms(payload, secret):
    out = _safe_log(payload)
    assert secret not in out
    assert "[REDACTED]" in out


@pytest.mark.parametrize("payload", [
    "embeddings batch 42",
    "author: velan",
    "secretary: anna",
    "token_count: 42",
    "op-name",
])
def test_safe_log_keeps_honest_neighbours(payload):
    assert _safe_log(payload) == payload


def test_safe_log_still_one_bounded_line():
    out = _safe_log("password: alpha\nbeta " + "x" * 500)
    assert "\n" not in out
    assert "alpha" not in out and "beta" not in out
    assert len(out) <= 200
