"""Cc / FORMAT_MN twins and phantom queries in query_fingerprint.

Probed 2026-12-16: control chars (NUL/BEL/ESC/DEL/C1) and every
central FORMAT_MN glyph (Mongolian FVS, Egyptian mirror/damage
modifiers, Khitan filler) inside a query minted a parallel
fingerprint for the same visible query, and a query of only
controls or punctuation ("...", "$", "___") attested a real
query identity with no visible base a reader can name.
"""
import pytest

from core.recall_telemetry import query_fingerprint
from core.text_utils import FORMAT_MN_GLYPHS


@pytest.mark.parametrize("ch", ["\x00", "\x07", "\x08", "\x0e", "\x1b",
                                "\x7f", "\x80", "\x84", "\x86", "\x9f"])
def test_control_chars_do_not_split_fingerprint(ch):
    assert query_fingerprint("hel" + ch + "lo world") == \
        query_fingerprint("hello world")
    assert query_fingerprint(ch + "hello" + ch) == \
        query_fingerprint("hello")


@pytest.mark.parametrize("ch", sorted(FORMAT_MN_GLYPHS))
def test_format_mn_glyphs_do_not_split_fingerprint(ch):
    assert query_fingerprint("hello" + ch + " world") == \
        query_fingerprint("hello world")


@pytest.mark.parametrize("phantom", ["\x00\x07", "...", "---", "___",
                                     "$", "///", "?!"])
def test_phantom_query_attests_nothing(phantom):
    with pytest.raises(ValueError):
        query_fingerprint(phantom)


def test_honest_queries_stay_distinct_and_legal():
    # Whitespace controls still separate words, punctuation still
    # significant beside a visible base, accents still meaningful.
    assert query_fingerprint("hello\tworld") == \
        query_fingerprint("hello world")
    assert query_fingerprint("hello\x85world") == \
        query_fingerprint("hello world")
    assert query_fingerprint("hello!") != query_fingerprint("hello")
    assert query_fingerprint("$100") != query_fingerprint("100")
    assert query_fingerprint("café") != query_fingerprint("cafe")
    assert len(query_fingerprint("☀")) == 64
    assert len(query_fingerprint("привет мир")) == 64
