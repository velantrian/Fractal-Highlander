"""Egyptian-blank / format-Mn twins at the Graphiti client boundary.

core/graphiti_client.py kept its own pre-wave invisible table: Egyptian
full/half blank U+13441/U+13442 (Lo) and musical null notehead U+1D159
(So) counted as a visible base, so a blank alone attested a configured
URI/user/password and "bolt://host"+blank minted a parallel database
identity; invisible format-Mn (Mongolian FVS, Egyptian mirror/damaged
U+13440/U+13447-U+13455, Khitan filler U+16FE4) survived inside
identity/password as a twin, and a blank-only embedding input was paid
for as phantom content. Lost sign U+13443 / real notehead U+1D158 /
café / Велан stay legal.
"""
import asyncio

import pytest

from core.graphiti_client import (
    CustomEmbedder,
    _clean_identity_field,
    _clean_password,
    _has_visible,
    _has_visible_base,
)
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = (
    ["\u180b", "\u180c", "\u180d", "\u180f", "\U00013440", "\U00016fe4"]
    + [chr(cp) for cp in range(0x13447, 0x13456)]
)


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_identity_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_identity_field("bolt://host" + glyph, what="uri", max_chars=2048)
    with pytest.raises(ValueError):
        _clean_identity_field("velan" + glyph, what="user", max_chars=512)


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_alone_is_not_identity_or_password(glyph):
    with pytest.raises(ValueError):
        _clean_identity_field(glyph, what="uri", max_chars=2048)
    with pytest.raises(ValueError):
        _clean_password(glyph)
    assert not _has_visible(glyph)
    assert not _has_visible_base(glyph)


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_password_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_password("secret" + glyph)


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_only_embedding_input_refused(glyph):
    with pytest.raises(ValueError):
        asyncio.run(CustomEmbedder().create(glyph))
    with pytest.raises(ValueError):
        asyncio.run(CustomEmbedder().create_batch(["real text", glyph]))


def test_visible_neighbours_stay_legal():
    for value in ["bolt://host", "café", "Велан", LOST_SIGN, "\U0001d158"]:
        assert _clean_identity_field(value, what="user", max_chars=512) == value
        assert _clean_password(value) == value
        assert _has_visible(value) and _has_visible_base(value)
