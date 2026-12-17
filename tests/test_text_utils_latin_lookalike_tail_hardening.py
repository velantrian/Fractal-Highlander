"""Centre tail: Latin look-alike blocks the first wave stopped short of.

An exhaustive scan (every L* codepoint whose Unicode name contains
LATIN, plus every Lm) found the latin-lookalike bucket ended at
U+1D7F, so Phonetic Extensions Supplement letters (U+1D80-U+1D9A,
e.g. LATIN SMALL LETTER B WITH PALATAL HOOK), Latin Extended-F
modifier capitals (U+10780), Latin Extended-G (U+1DF00-U+1DF2A) and
U+2184 LATIN SMALL LETTER REVERSED C still mixed freely with plain
Latin -- "vel" + U+1D80 + "n" minted a parallel owner partition
beside "velan". The Lisu bucket likewise missed its supplement
letter U+11FB0 LISU LETTER YHA. Warang Citi / Vai / Bamum / Miao
were classified in the same scan: distinct syllabary/logograph
shapes, no Latin twins, so their mixes stay unrestricted like Han.
Pure identifiers in any one block stay valid.
"""
import pytest

from core.instance import get_instance_user_id
from core.model_policy import default_model_for_context
from core.text_utils import is_mixed_script_identifier

# One glyph per missed block.
TAIL_LOOKALIKES = [
    "ᶀ",  # U+1D80 LATIN SMALL LETTER B WITH PALATAL HOOK
    "ᶉ",  # U+1D89 LATIN SMALL LETTER R WITH PALATAL HOOK
    "ᶏ",  # U+1D8F LATIN SMALL LETTER A WITH RETROFLEX HOOK
    "ↄ",  # U+2184 LATIN SMALL LETTER REVERSED C
    "\U00010780",  # MODIFIER LETTER SMALL CAPITAL AA (Latin Ext-F)
    "\U0001df00",  # U+1DF00 LATIN SMALL LETTER FENG DIGRAPH (Ext-G)
    "\U0001df02",  # U+1DF02 LATIN LETTER SMALL CAPITAL TURNED G
    "\U00011fb0",  # U+11FB0 LISU LETTER YHA (Lisu Supplement)
]


@pytest.mark.parametrize("glyph", TAIL_LOOKALIKES)
def test_tail_lookalike_mixed_with_latin_is_refused(glyph):
    assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier(glyph + "velan") is True
    assert is_mixed_script_identifier("вел" + glyph + "н") is True


@pytest.mark.parametrize("glyph", TAIL_LOOKALIKES)
def test_tail_lookalike_owner_id_is_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "vel" + glyph + "n")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_tail_lookalike_model_routing_is_refused_loudly():
    with pytest.raises(ValueError):
        default_model_for_context("summᶀry")
    with pytest.raises(ValueError):
        default_model_for_context("summ\U00011fb0ry")


def test_pure_single_block_ids_stay_valid(monkeypatch):
    for pure in ("ᶀᶉᶏ", "\U0001df00\U0001df02", "velan", "велан", "café"):
        assert is_mixed_script_identifier(pure) is False
    # Lisu main block + supplement letter is one script, not a mix.
    assert is_mixed_script_identifier("ꓮ\U00011fb0") is False
    monkeypatch.setenv("FRACTAL_USER_ID", "ᶀᶉᶏ")
    assert get_instance_user_id() == "ᶀᶉᶏ"


def test_distinct_shape_scripts_stay_unrestricted():
    # Reclassified 2026-12-16 against UTS #39 confusables.txt v18:
    # Warang Citi / Vai / Bamum / Miao do hold Latin twins (see
    # test_warang_vai_bamum_miao_canadian_lookalike_fold_hardening),
    # so mixing them into a Latin identifier is refused; a script
    # with no Latin twins (Han) stays unrestricted.
    for glyph in ("\U000118a0", "ꔀ", "ꚠ", "\U00016f00"):
        assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier("vel中n") is False
    assert default_model_for_context("summary") == "gpt-5.6-luna"
