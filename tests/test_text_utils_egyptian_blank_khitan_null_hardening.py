"""Centre blank/invisible glyphs left open by the prompt_boundary pass.

Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
notehead (U+1D159, So) render as a gap; Egyptian mirror/damaged
modifiers (U+13440, U+13447-U+13455, Mn) and Khitan small script
filler (U+16FE4, Mn) render as nothing. prompt_boundary already
escapes them, but the text_utils centre kept them, so the same
memory fingerprinted as a different episode and a blank-only text
normalised to a non-empty identity nobody can read back.
Lost signs (U+13443-U+13446) and real noteheads/hieroglyphs are
visible and must stay distinct.
"""
import pytest

from core.text_utils import (
    fingerprint,
    is_correction_text,
    legacy_fingerprint,
    normalize_entity_name,
    normalize_fact,
    normalize_query,
    normalize_text,
    strip_invisible_glyphs,
)

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
INVISIBLE = ["\U00013440", "\U00016fe4"] + [
    chr(cp) for cp in range(0x13447, 0x13456)
]
VISIBLE = ["\U00013443", "\U00013446", "\U0001d158", "\U00013000"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_glyph_separates_words_like_a_space(glyph):
    assert normalize_text(f"velan{glyph}memory") == "velan memory"
    assert fingerprint(f"velan{glyph}memory") == fingerprint("velan memory")
    assert normalize_fact(f"velan{glyph}memory") == "velan memory"
    assert normalize_query(f"velan{glyph}memory") == "velan memory"


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_modifier_glues_like_other_format_glyphs(glyph):
    assert normalize_text(f"velan{glyph}memory") == "velanmemory"
    assert fingerprint(f"velan{glyph}memory") == fingerprint("velanmemory")


@pytest.mark.parametrize("glyph", BLANKS + INVISIBLE)
def test_blank_or_invisible_alone_is_empty(glyph):
    assert normalize_text(glyph) == ""
    assert strip_invisible_glyphs(glyph) == ""
    assert normalize_entity_name(glyph) is None


@pytest.mark.parametrize("glyph", BLANKS + INVISIBLE)
def test_strip_invisible_removes_twin_inside_identifier(glyph):
    assert strip_invisible_glyphs(f"velan{glyph}") == "velan"
    assert strip_invisible_glyphs(f"data{glyph}.txt") == "data.txt"


def test_correction_marker_split_by_blank_still_detected():
    assert is_correction_text("это\U00013441ошибка")
    assert is_correction_text("это\U0001d159ошибка")


@pytest.mark.parametrize("glyph", VISIBLE)
def test_visible_neighbours_stay_distinct(glyph):
    assert normalize_text(f"velan{glyph}memory") != "velan memory"
    assert normalize_text(f"velan{glyph}memory") != "velanmemory"
    assert strip_invisible_glyphs(glyph) == glyph
    assert fingerprint(glyph) != fingerprint("")


def test_legacy_fingerprint_untouched():
    # Stored proof keys under the old scheme must still resolve.
    assert legacy_fingerprint("velan\U00013441memory") != legacy_fingerprint(
        "velan memory"
    )


def test_honest_text_unchanged():
    assert normalize_text("Velan memory") == "velan memory"
    assert normalize_text("𓀀 hieroglyph") == "𓀀 hieroglyph"
