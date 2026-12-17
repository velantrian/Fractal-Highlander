"""Homoglyph credential keys must meet the same redaction policy.

Found by the Antigravity sandbox pass (2026-12-15), transferred here
with the neighbouring hole closed: a homoglyph header/phrase key
(paѕsword:, cооkie:, аuthorization:) redacted only the first
word/pair, leaving the rest of the line open.
"""
from experience.redaction import REDACTED, redact_text, redact_value


def test_cyrillic_and_supplement_homoglyph_keys_redacted():
    cases = [
        "ap\u0456_key=sk_secret_12345",
        "pa\u0455sword=hunter2_secret",
        "passwor\u0501=hunter2_secret",
        "se\u0441ret_key=top_secret_val",
        '"ap\u0456_key": "sk_secret_12345"',
        "pa\u0455sword: hunter2_secret",
    ]
    for raw in cases:
        out = redact_text(raw)
        assert REDACTED in out, f"failed to redact {raw!r}: got {out!r}"
        assert "secret" not in out, f"secret leaked in {raw!r}: got {out!r}"


def test_all_homoglyph_key_without_latin_redacted():
    # Zero ASCII Latin letters: Cyrillic а, р, і, к, е, у -> api_key.
    raw = "\u0430\u0440\u0456_\u043a\u0435\u0443=all_cyrillic_secret_99"
    assert redact_text(raw) == f"\u0430\u0440\u0456_\u043a\u0435\u0443={REDACTED}"
    # Pure Russian sensitive key still redacts in its own form.
    ru_raw = "\u043f\u0430\u0440\u043e\u043b\u044c=pure_russian_secret"
    assert redact_text(ru_raw) == f"\u043f\u0430\u0440\u043e\u043b\u044c={REDACTED}"


def test_homoglyph_dict_keys_redacted_benign_kept():
    payload = {
        "ap\u0456_key": "leak_1",
        "pa\u0455sword": "leak_2",
        "passwor\u0501": "leak_3",
        "\u0430\u0440\u0456_\u043a\u0435\u0443": "leak_4",
        "\u043f\u0430\u0440\u043e\u043b\u044c": "leak_5",
        "\u0438\u043c\u044f": "Велан",
        "token_count": 42,
        "secretary": "alice",
    }
    redacted = redact_value(payload)
    for key in list(payload)[:5]:
        assert redacted[key] == REDACTED, key
    assert redacted["\u0438\u043c\u044f"] == "Велан"
    assert redacted["token_count"] == 42
    assert redacted["secretary"] == "alice"


def test_homoglyph_phrase_and_cookie_headers_redacted_to_eol():
    cases = [
        ("pa\u0455sword: alpha beta gamma", "pa\u0455sword: "),
        ("c\u043e\u043ekie: session=abc; theme=dark", "c\u043e\u043ekie: "),
        ("s\u0435t-cookie: a=b; Path=/; HttpOnly", "s\u0435t-cookie: "),
        ("s\u0435ed phrase: alpha beta gamma", "s\u0435ed phrase: "),
        ("mnem\u043enic: alpha beta gamma", "mnem\u043enic: "),
        ("my_password: alpha beta gamma", "my_password: "),
    ]
    for raw, prefix in cases:
        assert redact_text(raw) == f"{prefix}{REDACTED}", raw


def test_homoglyph_authorization_header():
    # Known scheme keeps its label; only the value token is redacted.
    raw = "\u0430uthorization: Bearer abcdefghij trailing"
    assert redact_text(raw) == f"\u0430uthorization: Bearer {REDACTED} trailing"
    # Unknown scheme: params are credential material to end of line,
    # for the twin spelling and the plain one alike.
    for raw in ("\u0430uthorization: Custom abc def ghi",
                "authorization: Custom abc def ghi"):
        out = redact_text(raw)
        assert out.endswith(REDACTED), raw
        assert "def" not in out and "ghi" not in out, raw
    # Quoted known-scheme value keeps its quotes.
    assert redact_text('authorization: Bearer "quotedsecret"') == \
        f'authorization: Bearer "{REDACTED}"'


def test_benign_text_survives_homoglyph_pass():
    assert redact_text("город=Гамбург") == "город=Гамбург"
    assert redact_text("name=Velan") == "name=Velan"
    assert redact_text("token_count=450") == "token_count=450"
    assert redact_text("cookie recipe: chocolate chips") == \
        "cookie recipe: chocolate chips"
    assert redact_text("пароль: alpha beta") == f"пароль: {REDACTED}"
