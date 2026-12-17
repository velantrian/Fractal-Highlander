"""Speed axis from the 2026-12-16 dedupe_review cycle: normalize_text
was regex-heavy on large bodies because _strip_format ran the huge
format/blank/Mc-virama classes over every character even when the
text carried no invisible glyph at all (the honest common case).

The fast path must be exactly equivalent: clean ASCII/BMP/supplementary
text returns untouched without touching the heavy classes, and every
invisible class still strips exactly as before.
"""
import pytest

import core.text_utils as tu
from core.text_utils import normalize_text, strip_invisible_glyphs


class _Exploding:
    def sub(self, *a, **k):
        raise AssertionError("heavy regex touched on clean text")

    def search(self, *a, **k):
        raise AssertionError("heavy regex touched on clean text")

    def match(self, *a, **k):
        raise AssertionError("heavy regex touched on clean text")


@pytest.mark.parametrize("clean", [
    "Hello world memory evidence",
    "Велан память доказательство происхождение",
    "café naïve — тест «кавычки» 123",
    "記憶証拠来歴検証者観察者",
    "αβγ Ωμέγα",
])
def test_clean_bmp_text_skips_heavy_classes(monkeypatch, clean):
    monkeypatch.setattr(tu, "_FORMAT_RE", _Exploding())
    monkeypatch.setattr(tu, "_BLANK_RE", _Exploding())
    monkeypatch.setattr(tu, "_MC_VIRAMA_RE", _Exploding())
    assert tu._strip_format(clean) == clean
    assert strip_invisible_glyphs(clean) == clean


@pytest.mark.parametrize("dirty,free,ident", [
    ("velan\u200bmemory", "velanmemory", "velanmemory"),      # ZWSP Cf
    ("velan\u00admemory", "velanmemory", "velanmemory"),      # soft hyphen
    ("это\u2800ошибка", "это ошибка", "этоошибка"),           # braille blank
    ("a\ue000b", "ab", "ab"),                                  # private use
    ("a\U000e0001b", "ab", "ab"),                              # supplementary Cf
    ("a\U000f0000b", "ab", "ab"),                              # supplementary PUA
    ("a\U00013441b", "a b", "ab"),                             # Egyptian blank
    ("a\U0001d159b", "a b", "ab"),                             # musical null
    ("velan\ua9c0", "velan", "velan"),                         # foreign Mc virama
    ("velan\U000111c0", "velan", "velan"),                     # supplementary Mc
    ("a\u115fb", "a b", "ab"),                                 # Hangul filler blank
    ("a\u180bb", "ab", "ab"),                                  # Mongolian FVS
])
def test_invisible_classes_still_strip_exactly(dirty, free, ident):
    assert tu._strip_format(dirty) == free
    assert strip_invisible_glyphs(dirty) == ident


def test_honest_supplementary_text_unchanged():
    # Emoji / Deseret / Egyptian lost signs are visible: fast path must
    # not strip or refuse them.
    for clean in ["Велан 🏔 память ✨", "𐐠𐐬𐐻", "a\U00013443b", "𝄞 music"]:
        assert tu._strip_format(clean) == clean
        assert strip_invisible_glyphs(clean) == clean


def test_native_mc_virama_kept_in_free_text():
    # Javanese pangkon after a Javanese base is meaningful.
    native = "\ua98f\ua9c0"
    assert tu._strip_format(native) == native
    # Identifier keys drop it outright.
    assert strip_invisible_glyphs(native) == "\ua98f"


def test_normalize_whitespace_and_yo_equivalence():
    assert normalize_text("  Велан\t\n  Ёлка\u00a0память\u2003доказательство ") == \
        "велан елка память доказательство"
    assert normalize_text("Hello\u200b  WORLD") == "hello world"
    assert normalize_text("") == ""
    assert normalize_text(" \t\n ") == ""
