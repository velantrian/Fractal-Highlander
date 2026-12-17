"""Mc viramas / musical stems (9) + CGJ U+034F in the last modules whose
invisible sets lacked them.

eval/retrieval_eval was the real hole: its _INVISIBLE_RE had neither the
9 Mc-virama/musical-stem glyphs nor U+034F, so a query twin
("what<virama> themes") was stored verbatim in the report and a label
twin passed _clean_label (case_id was saved only by the mixed-script
check, collections/query were not). gateway/late_writes refused twins
only accidentally via is_mixed_script_identifier; the glyphs now belong
to their invisible sets explicitly, so the refusal does not depend on
the virama's script differing from the word's.
"""
import pytest

from core.gateway import _plain, _plain_permission
from core.graphrag_policy import RetrievalMode
from core.late_writes import _diagnostic_token, _require_id
from eval.retrieval_eval import EvalCase, _clean_label, evaluate_case

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
GLYPHS = VIRAMAS + ["\u034f"]


@pytest.mark.parametrize("glyph", GLYPHS)
def test_retrieval_label_refuses_invisible_twin(glyph):
    with pytest.raises(ValueError):
        _clean_label("case-1" + glyph, "case_id")
    with pytest.raises(ValueError):
        _clean_label("Велан" + glyph, "case_id")
    assert _clean_label("case-1", "case_id") == "case-1"
    assert _clean_label("Велан", "case_id") == "Велан"


@pytest.mark.parametrize("glyph", GLYPHS)
def test_retrieval_query_refuses_invisible_twin(glyph):
    with pytest.raises(ValueError):
        EvalCase("case-1", "what" + glyph + " themes",
                 RetrievalMode.GLOBAL, ("episodes",))
    with pytest.raises(ValueError):
        EvalCase("case-1", "th" + glyph + "emes across projects",
                 RetrievalMode.GLOBAL, ("episodes",))


@pytest.mark.parametrize("glyph", GLYPHS)
def test_retrieval_requested_mode_refuses_invisible_twin(glyph):
    case = EvalCase("case-1", "what themes", RetrievalMode.GLOBAL,
                    ("episodes",))
    with pytest.raises(ValueError):
        evaluate_case(case, "auto" + glyph)


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_gateway_plain_and_permission_refuse_virama_twin(glyph):
    with pytest.raises(ValueError):
        _plain("personal" + glyph, "approver")
    with pytest.raises(ValueError):
        _plain("reviewed by Velan" + glyph, "provenance")
    with pytest.raises(ValueError):
        _plain_permission("exec" + glyph + "full")
    assert _plain("Велан", "approver") == "Велан"
    assert _plain("café", "approver") == "café"


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_late_writes_id_and_diagnostic_refuse_virama_twin(glyph):
    with pytest.raises(ValueError):
        _require_id("personal" + glyph, "group_id")
    with pytest.raises(ValueError):
        _diagnostic_token("OPEN" + glyph, "state")
    assert _require_id("personal", "group_id") == "personal"
    _diagnostic_token("OPEN", "state")


def test_visible_mc_and_honest_text_stay_legal():
    # U+093E is a visible Mc vowel sign, not a virama: it must survive.
    case = EvalCase("case-का", "what का themes", RetrievalMode.GLOBAL,
                    ("episodes",))
    assert case.query == "what का themes"
    assert _clean_label("café", "case_id") == "café"
