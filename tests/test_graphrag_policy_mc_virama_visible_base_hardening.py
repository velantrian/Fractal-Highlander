"""GraphRAG policy: Mc-virama cue splitting and currency phantoms.

_normalize_query dropped blank/Co/Cn/VS/Cf glyphs but not the nine Mc
viramas / musical stems or Me enclosing marks, so "th<virama>emes" split
the cue word and evaded GLOBAL routing, and "wh<virama>y" evaded DRIFT.
The visible-base check counted any S category, so a bare "$"/"€" (Sc)
was attested with a routing plan and as a plan reason, and reason
accepted virama/VS/Mn/Me invisible twins into receipts. Invented values.
"""
import pytest

from core.graphrag_policy import RetrievalMode, RetrievalPlan, plan_retrieval

_MC_VIRAMAS = (
    "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d"
)


def _plan(reason):
    return RetrievalPlan(
        RetrievalMode.LOCAL, RetrievalMode.LOCAL,
        True, True, True, False, 0.0, 1.0, reason,
    )


@pytest.mark.parametrize("glyph", list(_MC_VIRAMAS))
def test_virama_inside_cue_word_does_not_evade_routing(glyph):
    assert plan_retrieval("th" + glyph + "emes").effective_mode is RetrievalMode.GLOBAL
    assert plan_retrieval("wh" + glyph + "y").effective_mode is RetrievalMode.DRIFT
    assert plan_retrieval("themes").effective_mode is RetrievalMode.GLOBAL


@pytest.mark.parametrize("glyph", ["\u20dd", "\u20e3"])  # Me enclosing marks
def test_enclosing_mark_inside_cue_word_does_not_evade_routing(glyph):
    assert plan_retrieval("th" + glyph + "emes").effective_mode is RetrievalMode.GLOBAL


@pytest.mark.parametrize("phantom", ["$", "€", "£", "$ €", "€£"])
def test_currency_only_query_is_not_attested(phantom):
    with pytest.raises(ValueError):
        plan_retrieval(phantom)


@pytest.mark.parametrize("glyph", list(_MC_VIRAMAS) + ["\ufe0f", "\u20d0", "\u20dd"])
def test_reason_refuses_invisible_twins(glyph):
    with pytest.raises(ValueError):
        _plan("ok" + glyph)


@pytest.mark.parametrize("phantom", ["$", "€", "£"])
def test_reason_refuses_currency_phantom(phantom):
    with pytest.raises(ValueError):
        _plan(phantom)


def test_legit_queries_and_reasons_still_work():
    assert plan_retrieval("$100 budget").effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("☀").effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("का").effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("Велан themes").effective_mode is RetrievalMode.GLOBAL
    assert plan_retrieval("почему связь").effective_mode is RetrievalMode.DRIFT
    assert _plan("café").reason == "café"
    assert _plan("का").reason == "का"
    assert _plan("$100").reason == "$100"
    assert _plan("☀").reason == "☀"
