"""token_hashes must see erased text in every script, not only Latin/Cyrillic.

The containment screen hashed only [A-Za-z0-9 Cyrillic] tokens, so a Greek,
Hebrew, Arabic, Armenian, Georgian, Hindi, Thai, Korean or CJK secret
produced zero hashes and a derived copy carrying the same text was never
flagged; accented Latin (résumé, café, größte) fragmented below the length
floor, an invisible glyph inside a token split it under the floor, and a
grouped IBAN/card number hashed nothing at all.
"""
import hashlib

import pytest

from core.erasure_guard import token_hashes


def _share(erased: str, copy: str) -> bool:
    return bool(set(token_hashes(erased)) & set(token_hashes(copy)))


@pytest.mark.parametrize("text", [
    "αλφαβητα μυστικό",          # Greek
    "סודיות מוחלטת",              # Hebrew
    "سرية المعلومات",              # Arabic
    "գաղտնիություն",              # Armenian
    "საიდუმლოება",                # Georgian
    "गोपनीयता जानकारी",            # Hindi (Mc vowel signs)
    "สวัสดีชาวโลก",               # Thai (marks, no spaces)
    "비밀정보입니다",               # Korean
    "秘密情報です",                # Japanese
    "这是秘密信息",                # Chinese
    "résumé café",                # accented Latin
    "größte",                     # German ß + umlaut
    "münchen",                    # single umlaut token
])
def test_non_latin_cyrillic_text_hashes(text):
    assert token_hashes(text)


@pytest.mark.parametrize("erased,copy", [
    ("מְסוּוָג סוֹדִי", "מסווג סודי"),      # pointed vs unpointed Hebrew
    ("ٱلْمَعْلُومَات ٱلسِّرِّيَّة", "المعلومات السرية"),  # harakat + wasla alef
    ("שלוםםם", "שלומממ"),                  # Hebrew final vs regular letter
    ("münchen geheimnis", "munchen geheimnis"),
    ("straße", "strasse"),                  # ß casefolds to ss
    ("résumé", "resume"),
    ("cafe\u0301secret", "cafésecret"),     # NFD vs NFC
    ("ёлка12345", "елка12345"),             # ё/е writers interchange
    ("ſecretword", "secretword"),           # long s
    ("eﬀectword", "effectword"),            # ligature
    ("ｖｅｌａｎｔｒｉｍ", "velantrim"),        # fullwidth
    ("İstanbul", "istanbul"),               # dotted capital I
    ("zor\u200bblax", "zorblax"),           # zero-width space inside token
    ("zor\u2800blax", "zorblax"),           # braille blank inside token
    ("zor\u00adblax", "zorblax"),           # soft hyphen inside token
    ("zor\u180bblax", "zorblax"),           # Mongolian FVS inside token
    ("zor\ufe0fblax", "zorblax"),           # variation selector inside token
    ("hello world123", "hello\u2800world123"),   # blank glued between words
    ("hello world123", "hello\u200bworld123"),   # ZWSP glued between words
    ("秘密情報です", "秘密情報だ"),           # CJK run, different suffix
    ("这是秘密信息", "秘密信息在"),           # CJK run, different frame
    ("DE89 3704 0044 0532 0130 00", "DE89370400440532013000"),  # IBAN grouped
    ("4111 1111 1111 1111", "4111111111111111"),                # card grouped
    ("٣٧٠٤٠٠٤٤", "37040044"),              # Arabic-Indic digits
])
def test_copy_variant_shares_a_hash_with_erased(erased, copy):
    assert _share(erased, copy)


def test_plain_latin_cyrillic_hashes_unchanged():
    # Stored tombstones keep matching: plain tokens hash exactly as before.
    expected = sorted(
        hashlib.sha256(t.encode()).hexdigest()[:16]
        for t in {"zorblax-alpha", "zorblax", "alpha", "vault"})
    assert token_hashes("ZORBLAX-ALPHA vault") == expected
    expected_ru = [hashlib.sha256("приветствие".encode()).hexdigest()[:16]]
    assert token_hashes("приветствие") == expected_ru


def test_short_tokens_stay_unhashed_except_dense_cjk():
    assert token_hashes("abc abcd") == []
    assert token_hashes("αλφα") == []        # 4 Greek letters: under the floor
    assert token_hashes("秘密情")            # 3 dense CJK chars are distinctive
    # A hyphenated date hashes as one token, exactly as before the fix;
    # the digit-group rule must not add a second, joined hash for it.
    assert token_hashes("2026-12-16") == [
        hashlib.sha256(b"2026-12-16").hexdigest()[:16]]
    assert token_hashes("hello", cap=0) == []
