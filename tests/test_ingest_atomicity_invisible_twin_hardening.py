"""Invisible/blank twins must not mint parallel ingest identities.

core/ingest_atomicity.py was untouched since before the invisible
wave: _has_forbidden_chars knew only Cc/Cf/Cs/Zl/Zp, so braille
blank / Hangul filler / object-replacement / private-use /
noncharacter suffixes minted a parallel claim namespace, user,
episode uuid and token rendering as the honest one, invisible-only
ids attested a phantom identity, and decomposed (NFD) spelling was
a twin of the composed (NFC) claim.
"""
import pytest

from core.ingest_atomicity import (
    _clean_id, _clean_part, _inert_error_type, claim_key,
)

BLANKS = ["\u2800", "\u115f", "\u1160", "\ufffc", "\ue000", "\ufdd0",
          "\u034f", "\u17b4", "\u3164", "\uffa0"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_suffix_cannot_twin_claim_namespace(glyph):
    with pytest.raises(ValueError):
        claim_key("personal" + glyph, "fp")
    with pytest.raises(ValueError):
        claim_key("personal", "fp" + glyph)
    with pytest.raises(ValueError):
        claim_key("per" + glyph + "sonal", "fp")


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_suffix_cannot_twin_id(glyph):
    for field in ("user_id", "episode_uuid", "token", "receipt_id"):
        with pytest.raises(ValueError):
            _clean_id("u1" + glyph, field)


@pytest.mark.parametrize("glyph", BLANKS)
def test_invisible_only_id_refused(glyph):
    with pytest.raises(ValueError):
        _clean_id(glyph * 3, "user_id")
    with pytest.raises(ValueError):
        _clean_part(glyph * 3, "group_id")


def test_punctuation_only_id_refused():
    for value in ("...", "---", "***"):
        with pytest.raises(ValueError):
            _clean_id(value, "user_id")
        with pytest.raises(ValueError):
            _clean_part(value, "group_id")


def test_nfd_folds_to_nfc_claim():
    assert claim_key("cafe\u0301", "fp") == claim_key("caf\u00e9", "fp")
    assert _clean_id("cafe\u0301", "user_id") == "caf\u00e9"


def test_legit_ids_kept():
    assert claim_key("personal", "abc123") == "personal:abc123"
    assert claim_key("\u043f\u0440\u0438\u0432\u0435\u0442", "fp") \
        == "\u043f\u0440\u0438\u0432\u0435\u0442:fp"
    assert _clean_id("velan-\U0001f9e0", "user_id") == "velan-\U0001f9e0"
    assert _clean_id("\U0001f9e0", "user_id") == "\U0001f9e0"
    assert _clean_id("  u1  ", "user_id") == "u1"  # documented strip


def test_error_type_inerts_blank_and_private_use():
    out = _inert_error_type("Err\u2800or\ue000X\ufdd0Y\u20ddZ\ufe0f")
    assert "\u2800" not in out and "\ue000" not in out
    assert "\ufdd0" not in out and "\u20dd" not in out and "\ufe0f" not in out
    assert out.startswith("Err") and "or" in out
