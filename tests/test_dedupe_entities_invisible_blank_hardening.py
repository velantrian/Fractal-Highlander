"""Invisible/blank twins in entity dedupe identities (2026-12-15).

Private-use (Co), noncharacter (Cn) and blank-glyph suffixes used to pass
_clean_label/_clean, minting visually identical uuid/group_id/
normalized_name twins that hide real duplicates in a parallel namespace;
an invisible-only uuid attested as a real entity. Cn/CGJ/Khmer-filler
were refused for group_id only incidentally by the mixed-script check
and passed normalized_name and _clean outright.
"""

import pytest

from queries.dedupe_entities import _clean, _clean_label, group_entities

INVISIBLE_SUFFIXES = [
    "\ue000",  # private use Co
    "\U000f0000",  # private use Co, supplementary plane
    "\u0378",  # noncharacter Cn
    "\u2800",  # braille blank So
    "\u115f",  # Hangul filler Lo
    "\u1160",  # Hangul jungseong filler Lo
    "\ufffc",  # object replacement So
    "\u034f",  # combining grapheme joiner Mn
    "\u17b4",  # Khmer inherent aq Mn
    "\u3164",  # Hangul filler (NFKC-unstable)
    "\uffa0",  # halfwidth Hangul filler (NFKC-unstable)
]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
@pytest.mark.parametrize("field", ["entity uuid", "group_id", "normalized_name"])
def test_invisible_suffix_twin_refused(suffix, field):
    with pytest.raises(ValueError):
        _clean_label("owner" + suffix, field)
    assert _clean("owner" + suffix) is None


@pytest.mark.parametrize("value", ["\u2800", "\ue000", "\u0378", "\u115f", "\ufffc"])
def test_invisible_only_identity_refused(value):
    with pytest.raises(ValueError):
        _clean_label(value, "entity uuid")
    assert _clean(value) is None


def test_twin_group_does_not_hide_duplicates():
    honest = {"uuid": "u1", "name": "A", "normalized_name": "a", "group_id": "owner"}
    twin = {"uuid": "u2", "name": "A", "normalized_name": "a", "group_id": "owner\u2800"}
    with pytest.raises(ValueError):
        group_entities([honest, twin])


@pytest.mark.parametrize("value", ["Велан", "café", "owner-1", "\U0001f600team", "й"])
def test_honest_identities_kept(value):
    assert _clean_label(value, "group_id") == value
    assert _clean(value) == value
