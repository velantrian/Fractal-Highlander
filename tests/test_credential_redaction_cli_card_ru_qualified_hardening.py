"""Credential redaction residual (2026-12-17): CLI flags, labelled
payment shapes, qualified Russian forms, bracket/newline labels.

Probed twice identically against core.text_utils
redact_credential_text (83 forms, then 54): "sshpass -p <v>",
"curl -u user:<v>", "mysql -p<v>", "cred=/creds=", labelled
card/card_number/credit_card and iban (experience.redaction
already cuts card_number, the central core editor lagged),
bare "код: 123456", "одноразовый код 123456", "пароль от
почты:", "токен доступа:"/"ключ доступа <v>" (токен folds to
"token" but доступа broke the separator), "[password] <v>",
value on the next line, "pass phrase:", and bare whsec_/SG./
xai- shapes all echoed whole.  Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "abcdefghijklmnop123456"


@pytest.mark.parametrize(
    "text",
    [
        f"sshpass -p {S} ssh host",
        f"sshpass -p{S} ssh host",
        f"sshpass --password={S} ssh",
        f"curl -u velan:{S} https://example.com",
        f"curl --user=velan:{S} https://example.com",
        f"curl --user velan:{S} https://example.com",
        f"wget --user=velan:{S} https://example.com",
        f"mysql -p{S} -u root",
        f"mysqldump -u root -p{S} db",
        f"cred={S}",
        f"creds={S}",
        f"cred: {S} beta",
        f"<cred>{S}</cred>",
        "card: 4111111111111111",
        "card_number=4111111111111111",
        "credit_card=4111111111111111",
        "credit card number: 4111 1111 1111 1111",
        "my_card_number=4111111111111111",
        "iban: DE89370400440532013000",
        "iban: DE89 3704 0044 0532 0130 00",
        "код: 123456",
        "код=1234",
        "одноразовый код 123456",
        f"пароль от почты: {S}",
        f"пароль от почты: {S} beta",
        f"пароль от {S}",
        f"токен доступа: {S}",
        f"токен доступа {S}",
        f"ключ доступа {S}",
        f"password\n{S}",
        f"token\n{S}",
        f"пароль\n{S}",
        f"[password] {S}",
        f"[token] {S}",
        f"[пароль] {S}",
        f"pass phrase: {S}",
        f"pass-phrase: {S}",
        f"pass phrase {S}",
        f"whsec_{S}",
        f"SG.{S}.{S}",
        f"xai-{S}",
    ],
)
def test_residual_forms_are_cut(text):
    out = redact_credential_text(text)
    assert S not in out
    assert "4111" not in out
    assert "DE89" not in out
    if "код" in text:
        assert "123456" not in out
        assert "1234" not in out.replace("[redacted]", "")


@pytest.mark.parametrize(
    "text",
    [
        "curl -u velan https://example.com",
        "curl -u velan: https://example.com",
        "mysql -p appdb",
        "mysql -u root -p",
        "sshpass -e ssh host",
        "credit: 100",
        "credibility: high",
        "card: greeting",
        "card count: 3",
        "playing card: ace",
        "discard: 4111111111111111",
        "iban count: 2",
        "iban: DE89",
        "код ошибки: 404",
        "код страны: DE",
        "код: abc",
        "код: 404",
        "пароль от почты истёк",
        "токен доступа истёк",
        "ключ доступа истёк",
        "одноразовый код истёк",
        "password\nexpired yesterday",
        "[password] expired",
        "pass phrase policy: strong",
        "python -u app.py:42 error",
        "token count is 42",
        "password policy: strong",
    ],
)
def test_honest_neighbours_survive(text):
    assert redact_credential_text(text) == text


def test_labels_survive():
    out = redact_credential_text(f"curl -u velan:{S} https://example.com")
    assert out.startswith("curl -u velan:")
    assert out.endswith("https://example.com")
    out = redact_credential_text("iban: DE89370400440532013000")
    assert out.startswith("iban:")
