"""Redaction: invisible/percent twins, unterminated quotes, phrase keys.

A credential key spelled with a blank glyph, a private-use/tag char or
percent-encoding is the same key; an unterminated quoted value is still
credential material to end of line; seed phrase / mnemonic values are
multi-word. Benign look-alikes stay readable.
"""
from experience.redaction import redact_text, redact_value

SECRET = "qqq111zzz"


def test_blank_glyph_inside_key_text_and_dict():
    for glyph in ("\u2800", "\u3164", "\u115f", "\u1160", "\u17b4",
                  "\uffa0", "\ufffc", "\u00a0"):
        text = f"pass{glyph}word={SECRET}"
        assert SECRET not in redact_text(text), hex(ord(glyph))
        assert redact_value({f"pass{glyph}word": SECRET})[
            f"pass{glyph}word"] == "[REDACTED]"


def test_private_use_tag_variation_inside_key():
    for glyph in ("\ue000", "\U000e0061", "\ufe0f"):
        assert SECRET not in redact_text(f"pass{glyph}word={SECRET}")


def test_percent_encoded_key_and_separator():
    for text in (f"password%3D{SECRET}", f"password%3a{SECRET}",
                 f"%70assword={SECRET}", f"pass%77ord={SECRET}",
                 f"a%3Db%26password%3D{SECRET}"):
        assert SECRET not in redact_text(text), text
    assert redact_value({"pass%77ord": SECRET})["pass%77ord"] == "[REDACTED]"


def test_unterminated_quoted_value_redacted_to_eol():
    for text in (f'password="{SECRET}', f"password='{SECRET} trailing",
                 f'x="a" password="{SECRET}'):
        out = redact_text(text)
        assert SECRET not in out and "[REDACTED]" in out, text
    # Benign unterminated quote stays verbatim.
    assert redact_text('note="hello world') == 'note="hello world'


def test_phrase_and_code_credential_keys():
    for text in (f"otp={SECRET}", f"user_otp={SECRET}",
                 f"client_assertion={SECRET}",
                 "seed_phrase=alpha bravo charlie",
                 "mnemonic: alpha bravo charlie"):
        out = redact_text(text)
        assert SECRET not in out and "bravo" not in out, text
    assert redact_value({"otp": SECRET})["otp"] == "[REDACTED]"


def test_benign_lookalikes_stay_readable():
    for text in ("discount%3D10", "token_count=450", "otp_length=6",
                 "secretary=anna", "compass=north", 'x="a" y="b"'):
        assert redact_text(text) == text, text
    assert redact_value({"otp_length": 6})["otp_length"] == 6
