"""Group-id dot twins: middle-dot / full-stop look-alikes.

Probed 2026-12-16: ASCII "." is an honest group-id separator
("personal.x"), but its dot twins rendered as that separator while
partitioning separately -- "personal"+U+00B7+"x" beside "personal.x"
was accepted by config, search, dedupe and dedupe_review alike;
the NFKC dot twins (U+FF0E/U+2024/U+FE52/U+FF65/U+2025/U+2026)
were refused by the NFKC guards but waved through dedupe_review's
NFC-only check. Native-context dot punctuation is honest
orthography, not a twin: Catalan "l·l", Greek ano teleia, katakana
middle dot, Armenian/Arabic/... full stops stay legal between
native neighbours and are refused only in a foreign (Latin) id.
Refuse the twin, never canonicalise it onto the honest scope.
"""
import pytest

from core.config import MemorySettings
from core.dedupe_review import _clean_id
from core.text_utils import (
    IDENTIFIER_DOT_LOOKALIKES,
    has_identifier_dot_lookalike,
)
from queries.dedupe_entities import _clean_label, group_entities
from queries.search_strategies import _clean_group_id

TWINS = sorted(IDENTIFIER_DOT_LOOKALIKES)


def test_registry_covers_dot_twins():
    assert len(TWINS) == 34
    for glyph in ("\u00b7", "\u2027", "\u22c5", "\u30fb", "\uff0e",
                  "\u2024", "\ufe52", "\u2219", "\u2022"):
        assert glyph in IDENTIFIER_DOT_LOOKALIKES
    # Honest dot and honest separators are not twins.
    for glyph in (".", "-", "_", "'", ":"):
        assert glyph not in IDENTIFIER_DOT_LOOKALIKES
        assert not has_identifier_dot_lookalike(f"personal{glyph}x")


@pytest.mark.parametrize("twin", TWINS)
def test_config_group_id_dot_twins_refused(twin):
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=f"personal{twin}x")
    with pytest.raises(ValueError):
        MemorySettings(project_group_id=f"project{twin}x")


@pytest.mark.parametrize("twin", TWINS)
def test_search_group_id_dot_twins_refused(twin):
    assert _clean_group_id(f"personal{twin}x") is None


@pytest.mark.parametrize("twin", TWINS)
def test_dedupe_label_dot_twins_refused(twin):
    for field in ("group_id", "entity uuid", "normalized_name"):
        with pytest.raises(ValueError):
            _clean_label(f"personal{twin}x", field)


@pytest.mark.parametrize("twin", TWINS)
def test_dedupe_review_id_dot_twins_refused(twin):
    assert _clean_id(f"personal{twin}x") is None


def test_dot_twin_group_does_not_group_apart_silently():
    honest = {"uuid": "a", "name": "Graphiti",
              "normalized_name": "graphiti", "group_id": "personal.x"}
    twin = {"uuid": "b", "name": "Graphiti",
            "normalized_name": "graphiti",
            "group_id": "personal\u00b7x"}
    with pytest.raises(ValueError):
        group_entities([honest, twin])


def test_honest_dot_and_native_orthography_stay_legal():
    # Honest ASCII dot separator.
    assert MemorySettings(
        personal_group_id="personal.x").personal_group_id == "personal.x"
    assert _clean_group_id("personal.x") == "personal.x"
    assert _clean_label("personal.x", "group_id") == "personal.x"
    assert _clean_id("personal.x") == "personal.x"
    # Catalan ela geminada, Greek ano teleia, Armenian comma,
    # Arabic full stop: native context, not Latin twins.
    for value in ("l\u00b7l", "L\u00b7L", "col\u00b7lecci\u00f3",
                  "\u03b1\u00b7\u03b2",
                  "\u0561\u0576\u0582\u0576\u055d\u0561",
                  "\u0633\u0644\u0627\u0645\u06d4\u0633\u0644\u0627\u0645"):
        assert not has_identifier_dot_lookalike(value)
        assert _clean_group_id(value) == value
        assert _clean_label(value, "group_id") == value
        assert _clean_id(value) == value
    # Katakana middle dot between kana (config's stricter script
    # check already refused pure-katakana ids before this slice).
    kana = "\u30c6\u30b9\u30c8\u30fb\u30c7\u30fc\u30bf"
    assert not has_identifier_dot_lookalike(kana)
    assert _clean_group_id(kana) == kana
    assert _clean_label(kana, "group_id") == kana
    assert _clean_id(kana) == kana
    # The same glyphs in a Latin id are twins, edges included.
    assert has_identifier_dot_lookalike("personal\u00b7x")
    assert has_identifier_dot_lookalike("\u00b7personal")
    assert has_identifier_dot_lookalike("personal\u30fb")
