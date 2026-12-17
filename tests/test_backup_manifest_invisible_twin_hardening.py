"""Invisible-glyph restore twins beyond Cf/variation selectors.

The collision fold removed only Cf and variation selectors, so a file
named with a private-use (Co), noncharacter, braille-blank, Hangul/Khmer
filler, combining grapheme joiner or object-replacement glyph beside its
visible twin ("data<invisible>.txt" next to "data.txt") folded apart and
both verified as distinct backup files, though they render identically
and cannot be told apart on restore. The fold now reuses the single
invisible set from core.text_utils. A singleton invisible-named file
still inventories: it is intact on this filesystem.
"""
import pytest

from core.backup_manifest import inventory, verify_manifest, write_manifest
from core.text_utils import strip_invisible_glyphs

INVISIBLE = [
    "",        # private use (Co)
    "\U000f0000",  # supplementary private use
    "﷐",        # noncharacter FDD0
    "￾",        # noncharacter FFFE
    "\U0001fffe",  # supplementary noncharacter
    "⠀",        # braille blank
    "ᅠ",        # Hangul filler
    "឴",        # Khmer inherent aq
    "͏",        # combining grapheme joiner
    "￼",        # object replacement
]


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_twin_paths_are_refused(tmp_path, glyph):
    (tmp_path / "data.txt").write_bytes(b"real")
    (tmp_path / f"data{glyph}.txt").write_bytes(b"twin")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_singleton_invisible_name_still_inventories(tmp_path, glyph):
    (tmp_path / f"data{glyph}.txt").write_bytes(b"only")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_strip_invisible_glyphs_removes_blank_not_space():
    assert strip_invisible_glyphs("a⠀b") == "ab"
    assert strip_invisible_glyphs("a b") == "a b"
    with pytest.raises(TypeError):
        strip_invisible_glyphs(None)
