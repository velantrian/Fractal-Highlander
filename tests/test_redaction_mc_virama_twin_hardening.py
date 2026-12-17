"""Invisible glyphs splitting a credential key must not leak the value.

Mc viramas render as nothing after a base letter, Me enclosing marks
and Mn marks outside U+0300..U+036F are absent from the assignment key
charset, and Cf/Cn points outside the listed ranges end the key match
early -- "pass<invisible>word=hunter" was judged as benign "word=..."
in text and as pass_word in dicts, so the secret survived redaction.
"""
import pytest

from experience.redaction import REDACTED, redact_text, redact_value

SECRET = "hunter2secret"
# 7 Mc viramas + musical Mc, Me, Mn outside the combining block,
# Cn unassigned, Cf outside the listed ranges.
SPLITTERS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
    "\u20dd", "\u20d0", "\u0590", "\ufffe", "\U0001bca0", "\ufff9",
]


@pytest.mark.parametrize("splitter", SPLITTERS)
def test_split_password_key_redacted_in_text(splitter):
    out = redact_text(f"pass{splitter}word={SECRET}")
    assert SECRET not in out
    assert REDACTED in out


@pytest.mark.parametrize("splitter", SPLITTERS)
def test_split_password_key_redacted_in_dict(splitter):
    out = redact_value({f"pass{splitter}word": SECRET})
    assert list(out.values()) == [REDACTED]


@pytest.mark.parametrize("key", ["api\ua9c0key", "token\ua9c0",
                                 "client\ua9c0_secret", "pass\ua9c0word"])
def test_other_split_credential_keys(key):
    assert SECRET not in redact_text(f"{key}={SECRET}")
    assert list(redact_value({key: SECRET}).values()) == [REDACTED]


def test_split_password_phrase_redacted_to_eol():
    out = redact_text("pass\ua9c0word: correct horse battery staple")
    assert "correct" not in out and "staple" not in out


def test_split_authorization_and_cookie_redacted_to_eol():
    out = redact_text("authori\ua9c0zation: Basic dXNlcjpwYXNzd29yZA==")
    assert "dXNlcjpwYXNzd29yZA==" not in out
    out = redact_text("cook\ua9c0ie: theme=dark; pref=" + SECRET)
    assert SECRET not in out and "theme=dark" not in out


def test_split_seed_phrase_redacted_to_eol():
    out = redact_text("seed\ua9c0_phrase=alpha bravo charlie")
    assert "bravo" not in out and "charlie" not in out


def test_split_key_inside_benign_assignment_and_quoted_value():
    assert SECRET not in redact_text(f"x=pass\ua9c0word={SECRET}")
    out = redact_text('pass\ua9c0word="correct horse" tail')
    assert "correct" not in out and out.endswith("tail")


def test_benign_twins_and_honest_text_survive():
    assert redact_text("token\u200b_count=450") == "token\u200b_count=450"
    assert redact_text("secret\u200bary=ann") == "secret\u200bary=ann"
    assert redact_text("token_count=450 secretary=ann") == \
        "token_count=450 secretary=ann"
    # Devanagari Mc vowel signs are honest spelling, not a twin.
    assert redact_text("काम=value") == "काम=value"
    assert redact_value({"काम": "value", "token_count": 450}) == \
        {"काम": "value", "token_count": 450}
    assert redact_text("café=ouvert") == "café=ouvert"
    # Plain spellings keep their established rendering.
    assert redact_text("authorization: Bearer abcdefgh12345678") == \
        f"authorization: Bearer {REDACTED}"
