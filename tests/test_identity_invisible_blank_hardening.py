"""Identity link, blank-glyph pass: invisible twins of person/group/user.

"personal"+U+2800 (braille blank), U+FFFC, Hangul/Khmer fillers minted a
parallel partition/person that renders as the real one; invisible-only
and punctuation-only labels ("///", "...") attested an identity nothing
can be matched by; a driver uuid carrying a blank glyph or no letter/
digit was attested as the link. Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core.identity import _clean_label, _validated_link_facts

BLANK = [
    "\u2800",   # braille blank (So)
    "\ufffc",   # object replacement (So)
    "\u115f",   # Hangul choseong filler (Lo)
    "\u1160",   # Hangul jungseong filler (Lo)
    "\u3164",   # Hangul filler, NFKC-folds to U+1160
    "\uffa0",   # halfwidth filler, NFKC-folds to U+1160
    "\u17b4",   # Khmer inherent aq (Mn)
    "\u17b5",   # Khmer inherent aa (Mn)
]


@pytest.mark.parametrize("glyph", BLANK)
@pytest.mark.parametrize("field,base", [
    ("group_id", "personal"),
    ("user_id", "velan"),
    ("person_name", "Велан"),
])
def test_blank_glyph_twin_refused(field, base, glyph):
    with pytest.raises(ValueError):
        _clean_label(base + glyph, field)
    with pytest.raises(ValueError):
        _clean_label(glyph + base, field)


@pytest.mark.parametrize("value", ["\u2800", "\u115f\u1160", "///", "...", "---", "***"])
@pytest.mark.parametrize("field", ["group_id", "user_id", "person_name"])
def test_no_visible_basis_refused(field, value):
    with pytest.raises(ValueError):
        _clean_label(value, field)


@pytest.mark.parametrize("glyph", BLANK)
def test_uuid_blank_glyph_not_attested(glyph):
    result = NS(records=[{"other_users": 0, "other_persons": 0,
                           "uuid": "abc" + glyph + "def"}])
    with pytest.raises(LookupError):
        _validated_link_facts(result)


@pytest.mark.parametrize("uuid", ["///", "...", "\u2800"])
def test_uuid_without_visible_basis_not_attested(uuid):
    result = NS(records=[{"other_users": 0, "other_persons": 0, "uuid": uuid}])
    with pytest.raises(LookupError):
        _validated_link_facts(result)


def test_honest_labels_still_pass():
    assert _clean_label("personal", "group_id") == "personal"
    assert _clean_label("velan-1", "user_id") == "velan-1"
    assert _clean_label("Велан Velan", "person_name") == "Велан Velan"
    result = NS(records=[{"other_users": 0, "other_persons": 0,
                           "uuid": "550e8400-e29b-41d4-a716-446655440000"}])
    assert _validated_link_facts(result)[2].startswith("550e8400")
