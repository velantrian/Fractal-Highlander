"""Centre: Mc-virama twins in fingerprint / identifier / invisible strip.

Every identifier guard already refused the nine Mc viramas/musical
stems, but core.text_utils missed them: "velan memory"+U+A9C0
fingerprinted as a different episode, strip_invisible_glyphs kept the
twin apart, is_mixed_script_identifier accepted "velan"+U+A9C0, and
"это<virama> ошибка" evaded correction detection. Native-base use
(Javanese pangkon after a Javanese letter) is meaningful and stays.
"""
import pytest

from core.text_utils import (
    fingerprint, is_correction_text, is_mixed_script_identifier,
    legacy_fingerprint, normalize_entity_name, normalize_text,
    strip_invisible_glyphs,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_foreign_virama_twin_fingerprints_same(virama):
    assert fingerprint("velan memory" + virama) == fingerprint("velan memory")
    assert fingerprint(virama + "velan") == fingerprint("velan")
    assert fingerprint("velan" + virama + " memory") == fingerprint("velan memory")
    assert normalize_text("Велан" + virama) == "велан"


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_identifier_is_refused(virama):
    assert is_mixed_script_identifier("velan" + virama) is True
    assert normalize_entity_name("velan" + virama) is None
    assert strip_invisible_glyphs("data" + virama + ".txt") == "data.txt"


@pytest.mark.parametrize("virama", VIRAMAS)
def test_correction_marker_not_split_by_virama(virama):
    assert is_correction_text("это" + virama + " ошибка") is True


def test_native_base_virama_stays_meaningful():
    # Javanese ka + pangkon is a dead consonant, not ka: free text must
    # not collapse the two memories into one fingerprint.
    assert normalize_text("\ua98f\ua9c0") == "\ua98f\ua9c0"
    assert fingerprint("\ua98f\ua9c0") != fingerprint("\ua98f")
    # Visible Mc vowel signs were never in the set and stay.
    assert normalize_text("का") == "का"


def test_legacy_fingerprint_untouched():
    # Settlement proof keys stored under the old scheme still resolve.
    assert legacy_fingerprint("velan\ua9c0") != legacy_fingerprint("velan")
    assert legacy_fingerprint("Velan Memory") == fingerprint("velan memory")
