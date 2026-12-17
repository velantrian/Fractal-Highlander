"""Provider/payment credential shapes must not walk past redaction.

Probed 2026-12-16 with invented examples only: Stripe secret/restricted
and webhook keys (sk_live_/rk_live_/whsec_), a Telegram bot token and a
SendGrid key survived bare in text, and passcode / security_code / cvv /
card_number / connection_string assignments and dict values were kept
verbatim, although the same policy already redacts password/token.
Publishable pk_live_ keys and benign counters stay readable.
"""
import pytest

from experience.redaction import REDACTED, redact_text, redact_value

BARE_SECRETS = [
    "sk_" + "live_51H7exampleExampleExample1234567890",
    "sk_" + "test_51H7exampleExampleExample1234567890",
    "rk_" + "live_51H7exampleExample1234567890",
    "whsec_exampleExampleExample123456",
    "123456789:AAEexampleExampleExampleExample12",
    "SG.exampleExampleExample1.exampleExampleExampleExampleExample12",
    "xai-exampleExampleExample1234567890",
]


@pytest.mark.parametrize("secret", BARE_SECRETS)
def test_bare_provider_secrets_redacted(secret):
    out = redact_text(f"log {secret} end")
    assert secret not in out
    assert REDACTED in out
    assert out.endswith(" end")


@pytest.mark.parametrize(
    "text",
    [
        "passcode=alpha123",
        "my_passcode=alpha123",
        "passcode_hash=alpha123",
        "security_code=123",
        "cvv=123",
        "cvc=123",
        "card_number=4111111111111111",
        "credit_card_number=4111111111111111",
        "connection_string=Server=db;User=app;Password=hunter2;",
        "dsn=postgres://user:hunter2@db/app",
    ],
)
def test_sensitive_assignments_redacted(text):
    out = redact_text(text)
    for leaked in ("alpha123", "4111111111111111", "hunter2", "Server=db"):
        assert leaked not in out
    assert REDACTED in out


def test_passcode_phrase_runs_to_end_of_line():
    out = redact_text("passcode: alpha beta gamma\nnext line")
    assert "alpha" not in out and "gamma" not in out
    assert out.endswith("\nnext line")


def test_sensitive_dict_values_redacted():
    out = redact_value({
        "passcode": "alpha123",
        "security_code": "123",
        "cvv": "123",
        "card_number": "4111111111111111",
        "connection_string": "Server=db;Password=hunter2;",
        "token_count": 450,
    })
    assert out["passcode"] == REDACTED
    assert out["security_code"] == REDACTED
    assert out["cvv"] == REDACTED
    assert out["card_number"] == REDACTED
    assert out["connection_string"] == REDACTED
    assert out["token_count"] == 450


@pytest.mark.parametrize(
    "text",
    [
        "publishable pk_live_51H7exampleExample1234567890 end",
        "token_count=450 secretary=anna password_policy=strict",
        "passcode_length=6 card_number_last4=1111",
        "meeting at 12:30 tomorrow",
    ],
)
def test_honest_text_stays_readable(text):
    assert redact_text(text) == text
