"""Redaction leak/DAG hardening (2026-12-15): cookie pairs, URL userinfo,
PGP/truncated PEM, provider shapes, look-alike keys, subclass keys,
exponential sharing, benign-chain recursion. Invented values only."""

import json
import time

import pytest

from experience.redaction import redact_text, redact_value

S = "SECRETVALUE123"


@pytest.mark.parametrize(
    "text",
    [
        f"Cookie: a=1; session={S}; theme=dark",
        f"Set-Cookie: sid={S}; Path=/",
        f"https://user:{S}@example.com/path",
        f"https://{S}XYZ@example.com/",
        f"aws_access_key_id={S}",
        f"token_hash={S}",
        f"session={S}",
        f"sid={S}",
        f"auth={S}",
        "password: my secret phrase here",
        f"-----BEGIN PGP PRIVATE KEY BLOCK-----\n{S}\n"
        "-----END PGP PRIVATE KEY BLOCK-----",
        f"-----BEGIN PRIVATE KEY-----\n{S} truncated, no end",
        f"t\u03bfken={S}",  # Greek omicron
        f"passwo\u0301rd={S}",  # combining acute
        f"passw\u00f3rd={S}",  # precomposed twin
        r'"pass\u0077ord": "' + S + '"',  # JSON-escaped key
        f"\u043f\u0430\u0440\u043e\u043b\u044c={S}",  # пароль
        "sk-proj-" + "A" * 24,
        "ghp_" + "B" * 24,
    ],
)
def test_redact_text_leak_forms(text):
    out = redact_text(text)
    assert S not in out
    assert "my secret phrase" not in out


def test_redact_text_keeps_benign():
    text = "token_count=450, secretary: Anna, safe=value, caf\u00e9=ok"
    assert redact_text(text) == text
    assert redact_text("ssh://git@github.com/org/repo.git") == (
        "ssh://git@github.com/org/repo.git"
    )


def test_redact_value_lookalike_and_subclass_keys():
    out = redact_value(
        {
            "\u043f\u0430\u0440\u043e\u043b\u044c": S,
            "token_hash": S,
            "session": S,
            "token_count": 5,
        }
    )
    assert S not in str(out)
    assert out["token_count"] == 5

    class EvilStr(str):
        def __str__(self):  # lies about stored content
            return "safe"

    assert redact_value({EvilStr("password"): S}) == {"password": "[REDACTED]"}

    class Boom:
        def __str__(self):
            raise RuntimeError("boom")

    out = redact_value({Boom(): S, "ok": 1})
    assert out == {"[UNPRINTABLE_KEY]": "[REDACTED]", "ok": 1}
    assert redact_value("v", key=123) == "v"


def test_redact_value_dag_budget_and_chain_recursion():
    shared = ["leaf"]
    for _ in range(25):
        shared = [shared, shared]
    start = time.time()
    out = redact_value(shared)
    assert time.time() - start < 5
    assert "[TRUNCATED]" in json.dumps(out)
    # Small sharing still redacts at every occurrence.
    small = {"token": S}
    assert redact_value({"a": small, "b": small}) == {
        "a": {"token": "[REDACTED]"},
        "b": {"token": "[REDACTED]"},
    }
    # Benign assignment chain must not RecursionError.
    assert redact_text("x=" * 3000 + "y").startswith("x=x=")
    # Long separator-free text stays fast (no quadratic regex scan).
    start = time.time()
    assert redact_text("b" * 500_000) == "b" * 500_000
    assert time.time() - start < 5
