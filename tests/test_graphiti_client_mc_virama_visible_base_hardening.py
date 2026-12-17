"""Mc-virama twins + punctuation/currency phantoms at the Graphiti boundary.

core/graphiti_client.py kept its own pre-wave invisible table: the nine
Mc viramas / musical stems minted invisible twin URI/user/password
("bolt://host"+U+A9C0 digests as a parallel database identity), and
_has_visible counted every S/P category, so bare "$"/"€"/"..." attested
a configured endpoint/user/password. Identity and password now refuse
the viramas (and Me in the password, as identity already did) and
require an L/N/So visible base. Embedder prose is untouched: "$" and
"..." remain embeddable text.
"""
import pytest

from core.graphiti_client import (
    CustomEmbedder,
    _clean_identity_field,
    _clean_password,
)

VIRAMAS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]
PHANTOMS = ["$", "€", "...", "---", "+", "^", "_", "***"]


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_identity_virama_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_identity_field("bolt://host" + glyph, what="uri", max_chars=2048)
    with pytest.raises(ValueError):
        _clean_identity_field("velan" + glyph, what="user", max_chars=512)


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_password_virama_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_password("secret" + glyph)


def test_password_me_twin_refused():
    with pytest.raises(ValueError):
        _clean_password("secret\u20dd")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_identity_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _clean_identity_field(phantom, what="uri", max_chars=2048)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_password_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _clean_password(phantom)


@pytest.mark.parametrize("value", [
    "bolt://localhost:7687", "velan", "café", "Велан", "$100", "☀", "42",
])
def test_identity_legit_kept(value):
    assert _clean_identity_field(value, what="uri", max_chars=2048) == value


@pytest.mark.parametrize("value", ["correct horse", "p@ss w0rd!", "$100", "☀sun"])
def test_password_legit_kept(value):
    assert _clean_password(value) == value


@pytest.mark.asyncio
async def test_embedder_prose_phantom_still_embeddable(monkeypatch):
    import core.graphiti_client as gc

    async def fake_embedding(text):
        return [0.1, 0.2]

    monkeypatch.setattr(gc, "get_embedding", fake_embedding)
    embedder = CustomEmbedder.__new__(CustomEmbedder)
    assert await embedder.create("$") == [0.1, 0.2]
    assert await embedder.create("...") == [0.1, 0.2]
