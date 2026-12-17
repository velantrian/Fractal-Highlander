"""Group-id separator twins: dash/underscore/apostrophe look-alikes.

Probed 2026-12-16: ASCII "-"/"_"/"'" are honest group-id separators,
but their typographic twins rendered as that separator while
partitioning separately -- "personal"+U+2010+"x" beside "personal-x",
"o"+U+02BC+"brien" beside "o'brien". Config group ids accepted 10/25
twin glyphs, the search/dedupe group guards 13/25, and dedupe_review
24/25 (its NFC-only check waved every NFKC twin through). The
modifier-letter twins (U+02CD low macron, U+02BC/U+02B9) sit above
the latin-lookalike bucket, so the mixed-script guard never saw them.
Refuse the twin, never canonicalise it onto the honest scope; honest
ASCII separators and native-script hyphens stay legal. Registry later
grew 25 -> 27 with the undertie twins U+203F/U+2054 (authorship probe:
"owner"+U+203F+"1" minted a parallel author id); every consumer imports
the central registry, so the parametrisation below covers both.
"""
import pytest

from core.config import MemorySettings
from core.dedupe_review import _clean_id
from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES
from queries.dedupe_entities import _clean_label, group_entities
from queries.search_strategies import _clean_group_id

TWINS = sorted(IDENTIFIER_SEPARATOR_LOOKALIKES)


def test_registry_covers_dash_underscore_apostrophe_twins():
    # 27 + 9 quote/comma/prime twins (U+201A/U+201E/U+201B/U+2035/
    # U+201C/U+201D/U+201F/U+2033/U+2036, quote-twin probe 2026-12-16:
    # "velan\u201ax" minted a parallel id beside honest "velan,x")
    # + 2 triple primes (U+2034/U+2037, triple-prime probe 2026-12-16:
    # "velan\u2034x" beside honest "velan'''x")
    # + 7 modifier separator accents/primes (U+02C6/U+02C7/U+02C9/
    # U+02CA/U+02CB/U+02BA/U+02EE, instance-owner probe 2026-12-16:
    # "velan\u02c8x" minted a parallel owner; U+02C8/U+02CC pipe pair
    # lives in IDENTIFIER_PIPE_LOOKALIKES).
    assert len(TWINS) == 45
    for glyph in ("\u2010", "\u2013", "\u2014", "\u2212", "\u02cd",
                  "\u2017", "\u2019", "\u02bc", "\u203f", "\u2054"):
        assert glyph in IDENTIFIER_SEPARATOR_LOOKALIKES
    # Honest separators and native-script hyphens are not twins.
    for glyph in ("-", "_", "'", "\u058a", "\u05be", "\u301c"):
        assert glyph not in IDENTIFIER_SEPARATOR_LOOKALIKES


@pytest.mark.parametrize("twin", TWINS)
def test_config_group_id_twins_refused(twin):
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=f"personal{twin}x")
    with pytest.raises(ValueError):
        MemorySettings(project_group_id=f"project{twin}x")


@pytest.mark.parametrize("twin", TWINS)
def test_search_group_id_twins_refused(twin):
    assert _clean_group_id(f"personal{twin}x") is None


@pytest.mark.parametrize("twin", TWINS)
def test_dedupe_label_twins_refused(twin):
    for field in ("group_id", "entity uuid", "normalized_name"):
        with pytest.raises(ValueError):
            _clean_label(f"personal{twin}x", field)


@pytest.mark.parametrize("twin", TWINS)
def test_dedupe_review_id_twins_refused(twin):
    assert _clean_id(f"personal{twin}x") is None


def test_twin_group_does_not_group_apart_silently():
    # A stored twin group/normalized_name raises instead of forming a
    # second, visually identical dedupe group beside the honest one.
    honest = {"uuid": "a", "name": "Graphiti",
              "normalized_name": "graphiti", "group_id": "personal-x"}
    twin = {"uuid": "b", "name": "Graphiti",
            "normalized_name": "graphiti",
            "group_id": "personal\u2010x"}
    with pytest.raises(ValueError):
        group_entities([honest, twin])


def test_honest_spellings_stay_legal():
    assert MemorySettings(
        personal_group_id="velan-personal").personal_group_id \
        == "velan-personal"
    assert MemorySettings(
        personal_group_id="velan_personal").personal_group_id \
        == "velan_personal"
    assert _clean_group_id("personal-x") == "personal-x"
    assert _clean_group_id("o'brien") == "o'brien"
    assert _clean_label("personal-x", "group_id") == "personal-x"
    assert _clean_label("o'brien", "group_id") == "o'brien"
    assert _clean_id("personal-x") == "personal-x"
    assert _clean_id("chat:0123") == "chat:0123"
    # Native-script hyphen orthography is not a Latin separator twin.
    assert _clean_group_id("\u0561\u0576\u0582\u0576\u058a\u0561") \
        == "\u0561\u0576\u0582\u0576\u058a\u0561"
