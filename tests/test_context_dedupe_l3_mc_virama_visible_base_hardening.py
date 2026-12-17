"""context_builder / dedupe_entities / L3: Mc-virama twins + phantoms.

"Ada" + U+A9C0 (Mc virama, renders as nothing) passed every cleaner in
these three modules, minting a twin fact line, node id, dedupe merge key
and L3 profile partition beside the honest one. Currency/punctuation-only
identities ("$", "...") likewise attested as real ids/entities. Free
text (_one_line) keeps punctuation prose by prior contract.
Visible Mc vowel signs, emoji and "$100" stay legitimate.
"""
import pytest

from layers.l3_fractal import _clean_entity, _clean_identifier
from queries.context_builder import _clean_id, _one_line
from queries.dedupe_entities import _clean, _clean_label

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
PHANTOMS = ["...", "---", "$", "+", "^", "///", "==="]
HONEST = ["Ada", "Велан", "का", "Personा", "☀", "😀", "$100", "42"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_refused_everywhere(virama):
    twin = "Ada" + virama
    # Rendered text drops the invisible mark instead of printing a twin.
    assert _one_line(twin, 240) == "Ada"
    assert _clean_id(twin) is None
    assert _clean(twin) is None
    with pytest.raises(ValueError):
        _clean_label(twin, "entity uuid")
    with pytest.raises(ValueError):
        _clean_identifier(twin, "source id")
    with pytest.raises(ValueError):
        _clean_entity(twin)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_punctuation_currency_only_is_phantom(phantom):
    assert _clean_id(phantom) is None
    assert _clean(phantom) is None
    with pytest.raises(ValueError):
        _clean_label(phantom, "entity uuid")
    with pytest.raises(ValueError):
        _clean_identifier(phantom, "source id")
    with pytest.raises(ValueError):
        _clean_entity(phantom)


@pytest.mark.parametrize("honest", HONEST)
def test_honest_values_kept(honest):
    assert _one_line(honest, 240) == honest
    assert _clean_id(honest) == honest
    assert _clean(honest) == honest
    assert _clean_label(honest, "entity uuid") == honest
    assert _clean_identifier(honest, "source id") == honest
    assert _clean_entity(honest) == honest


def test_punctuated_prose_still_renders():
    assert _one_line("Hello, world!", 240) == "Hello, world!"
    assert _one_line("Цена: $100.", 240) == "Цена: $100."
