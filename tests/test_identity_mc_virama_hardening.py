"""Identity link, Mc-virama pass: invisible twins of person/group/user.

Mc-category viramas and musical stems render invisibly on a Latin or
Cyrillic base, so "personal"/"velan"/"Велан" plus one minted a parallel
partition/person/user that reads as the real one, and a driver uuid
carrying one (Mc, so the Mn/Me uuid check missed it) was attested as
the link. Visible Mc vowel signs stay legitimate. Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core.identity import _clean_label, _validated_link_facts

VIRAMAS = [
    "\ua953",        # Rejang virama (Mc)
    "\ua9c0",        # Javanese pangkon (Mc)
    "\U000111c0",    # Sharada sign virama (Mc)
    "\U00011235",    # Khojki sign virama (Mc)
    "\U0001134d",    # Grantha sign virama (Mc)
    "\U000116b6",    # Takri sign virama (Mc)
    "\U0001193d",    # Dives Akuru sign halanta (Mc)
    "\U0001d165",    # musical symbol combining stem (Mc)
    "\U0001d16d",    # musical symbol combining augmentation dot (Mc)
]


@pytest.mark.parametrize("glyph", VIRAMAS)
@pytest.mark.parametrize("field,base", [
    ("group_id", "personal"),
    ("user_id", "velan"),
    ("person_name", "Велан"),
])
def test_mc_virama_twin_refused(field, base, glyph):
    with pytest.raises(ValueError):
        _clean_label(base + glyph, field)
    with pytest.raises(ValueError):
        _clean_label(glyph + base, field)
    with pytest.raises(ValueError):
        _clean_label(base[:3] + glyph + base[3:], field)


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_uuid_mc_virama_not_attested(glyph):
    result = NS(records=[{"other_users": 0, "other_persons": 0,
                           "uuid": "abc" + glyph + "def"}])
    with pytest.raises(LookupError):
        _validated_link_facts(result)


def test_honest_labels_still_pass():
    assert _clean_label("personal", "group_id") == "personal"
    assert _clean_label("velan-1", "user_id") == "velan-1"
    assert _clean_label("Велан Velan", "person_name") == "Велан Velan"
    # Visible Mc vowel sign (Devanagari aa, U+093E) is honest text.
    assert _clean_label("क\u093e", "person_name") == "क\u093e"
    result = NS(records=[{"other_users": 0, "other_persons": 0,
                           "uuid": "550e8400-e29b-41d4-a716-446655440000"}])
    assert _validated_link_facts(result)[2].startswith("550e8400")
