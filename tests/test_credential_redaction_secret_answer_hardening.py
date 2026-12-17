"""Credential redaction residual (2026-12-17): secret/security
answer family.  "security answer:" was already cut, but
"secret answer:", "secretAnswer:", "answer to secret question:",
"maiden name:" and the Russian forms echoed whole through the
central core editor.  Probed twice identically: 13 holes / 17
forms, honest controls 6/6 clean.  Invented values only.
"""

import pytest

from core.text_utils import redact_credential_text

S = "Alpha123SecretValue"


@pytest.mark.parametrize(
    "text",
    [
        f"secret answer: {S}",
        f"secret answer={S}",
        f"secret answer {S}",
        f"secretAnswer: {S}",
        f"securityAnswer: {S}",
        f"security answer: {S}",
        f"answer to secret question: {S}",
        f"answer to the security question: {S}",
        f"secret question answer: {S}",
        f"security question answer: {S}",
        f"mother's maiden name: {S}",
        f"maiden name: {S}",
        f"секретный ответ: {S}",
        f"ответ на секретный вопрос: {S}",
        f"контрольный ответ: {S}",
        f"<secret_answer>{S}</secret_answer>",
        f"<secretAnswer>{S}</secretAnswer>",
        f"<maiden_name>{S}</maiden_name>",
        # Multi-word answer value: the tail must not survive.
        "secret answer: my first school name",
        "секретный ответ: моя первая школа",
    ],
)
def test_secret_answer_material_is_cut(text):
    out = redact_credential_text(text)
    assert S not in out
    assert "first school" not in out
    assert "первая школа" not in out
    assert "[redacted]" in out


@pytest.mark.parametrize(
    "text",
    [
        "secret answer policy is documented",
        "the secret answer to life is 42",
        "security answer count: 3",
        "answer: 42",
        "maiden name of the ship was Aurora",
        "secret question policy: rotate yearly",
        "secretary: office",
    ],
)
def test_honest_neighbours_stay(text):
    assert redact_credential_text(text) == text
