"""Redaction hang + digit-suffixed credential keys.

Probed 2026-12-16 (local checker): ASSIGNMENT_RE's quoted branch
``(?:\\\\.|(?!\\4).)*?`` overlaps on backslashes, so an unclosed
quoted value with escaped quotes backtracks exponentially --
``k="`` + ``a\\'``*18 took 0.13s, *25 did not finish in 9s; a
~100-char stdout hangs ingest (writer redacts before truncating).
Digit-suffixed credential keys (password1, token2, api_key2,
my_password1) and *_key_value forms (signing/encryption/master)
leaked verbatim in text and dicts, and math-bold/circled/
Armenian-twin password keys leaked in text while the dict path
already redacted them. Fail closed, linear scan; benign counters
(token_count, oauth2, sha256) stay readable.
"""
import time

import pytest

from experience.redaction import redact_text, redact_value

SECRET = "hunter2secret"


@pytest.mark.parametrize("n", [25, 60, 200])
def test_unclosed_quoted_assignment_is_linear(n):
    text = 'k="' + "a\\'" * n
    start = time.monotonic()
    redact_text(text)
    assert time.monotonic() - start < 1.0


def test_unclosed_quoted_password_still_redacted_fast():
    text = 'password="' + "a\\'" * 60
    start = time.monotonic()
    out = redact_text(text)
    assert time.monotonic() - start < 1.0
    assert "a\\'a" not in out


@pytest.mark.parametrize("key", [
    "password1", "password123", "token2", "api_key2", "my_password1",
    "pwd1", "auth2", "session2", "secret2", "bearer_token2",
    "signing_key_value", "encryption_key_value", "master_key_value",
    "my_signing_key_value",
])
def test_digit_and_key_value_credential_keys_redacted(key):
    assert SECRET not in redact_text(f"{key}={SECRET}")
    assert redact_value({key: SECRET})[key] != SECRET


@pytest.mark.parametrize("key", [
    "\U0001d429\U0001d41a\U0001d42c\U0001d42c\U0001d430\U0001d428"
    "\U0001d42b\U0001d41d",                      # math-bold password
    "\u24df\u24d0\u24e2\u24e2\u24e6\u24de\u24e1\u24d3",  # circled
    "pa\u057d\u057dword",                       # Armenian ս twins
    "passw\u0585rd",                            # Armenian օ twin
])
def test_lookalike_password_key_redacted_in_text(key):
    assert SECRET not in redact_text(f"{key}={SECRET}")


def test_benign_keys_stay_readable():
    for text in ("token_count=450", "oauth2=enabled", "sha256=abc123",
                 "password_policy=strict",
                 "monkey_business=open", "hockey_team=wins"):
        assert redact_text(text) == text, text
    assert redact_value({"token_count": 450}) == {"token_count": 450}


def test_quoted_value_semantics_kept():
    assert SECRET not in redact_text(f'password="{SECRET} with spaces"')
    assert SECRET not in redact_text(f"password='{SECRET}'")
    # Escaped quote inside a closed value does not end it early.
    assert SECRET not in redact_text(f'password="a\\"{SECRET}" tail=ok')
    assert redact_text('note="hello world"') == 'note="hello world"'
