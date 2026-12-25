"""Egyptian-blank / format-Mn twins in layers+queries periphery.

Core modules refused Egyptian full/half blank U+13441/U+13442 (Lo) and
musical null notehead U+1D159 (So), but layers/queries kept pre-wave
local blank sets: "Atlas"+blank minted a twin L2 entity, a blank alone
attested an L3 entity, "ep-1"+blank a parallel dedupe/context id,
"personal"+blank a twin search namespace. Invisible format-Mn
(Mongolian FVS, Egyptian mirror/damaged, Khitan filler) also survived
context_builder/dedupe_entities ids and L1/L2 rendering. Lost sign
U+13443 / real notehead U+1D158 / café / Велан stay legal.
"""
import pytest

from layers import l1_consolidation as l1
from layers import l2_semantic as l2
from layers import l3_fractal as l3
from queries import context_builder as cb
from queries import dedupe as dd
from queries import dedupe_entities as de
from queries import quality_check as qc
from queries import search_strategies as ss
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = (
    ["\u180b", "\u180c", "\u180d", "\u180f", "\U00013440", "\U00016fe4"]
    + [chr(cp) for cp in range(0x13447, 0x13456)]
)
ALL = BLANKS + FORMAT_MN


@pytest.mark.parametrize("glyph", ALL)
def test_l2_l3_twin_and_phantom_refused(glyph):
    with pytest.raises(ValueError):
        l2._clean_entity_name("Atlas" + glyph)
    assert not l2._clean_id("ep-1" + glyph)
    with pytest.raises(ValueError):
        l3._clean_identifier("ep-1" + glyph, "episode_uuid")
    with pytest.raises(ValueError):
        l3._clean_entity(glyph)


@pytest.mark.parametrize("glyph", ALL)
def test_queries_twin_refused(glyph):
    assert cb._clean_id("ep-1" + glyph) is None
    assert dd._clean_id("ep-1" + glyph) is None
    assert de._clean("u1" + glyph) is None
    assert qc._clean_label("Person" + glyph) is None
    assert ss._clean_group_id("personal" + glyph) is None


@pytest.mark.parametrize("glyph", ALL)
def test_rendering_drops_glyph(glyph):
    assert glyph not in l1._inert("факт" + glyph + "факт")
    assert glyph not in (cb._one_line("Ada" + glyph + "Lovelace", 100) or "")
    assert glyph not in l2._render_source("evidence" + glyph + "text")


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_only_is_not_visible(glyph):
    assert not l1._has_visible(glyph)
    assert cb._one_line(glyph, 100) is None
    assert l2._render_source(glyph) == ""


def test_honest_controls_stay_legal():
    assert l2._clean_entity_name("Atlas") == "Atlas"
    assert l3._clean_entity("Велан") == "Велан"
    assert l3._clean_entity(LOST_SIGN) == LOST_SIGN
    assert cb._clean_id("ep-1") == "ep-1"
    assert dd._clean_id("ep-1") == "ep-1"
    assert ss._clean_group_id("personal") == "personal"
    assert "𝄘" in (cb._one_line("note 𝄘 here", 100) or "")
