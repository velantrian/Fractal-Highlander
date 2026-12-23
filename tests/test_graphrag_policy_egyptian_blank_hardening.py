"""Egyptian blank / null notehead / invisible-Mn must not evade routing.

Probed 2026-12-16 ~04:30 CET: the local blank set lacked Egyptian
full/half blank U+13441/U+13442 (Lo) and musical null notehead
U+1D159 (So) -- "th<blank>emes" routed LOCAL instead of GLOBAL, a
blank-only query was attested with a LOCAL plan, and a blank-only /
blank-twinned plan reason was accepted. Invisible Mn modifiers
(Mongolian FVS, Egyptian mirror/damaged, Khitan filler) likewise
split cue words in the query normaliser. Visible neighbours (lost
sign U+13443, real notehead U+1D158, combining accents) stay legal.
"""
import pytest

from core.graphrag_policy import RetrievalMode, RetrievalPlan, plan_retrieval
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
             "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_glyph_inside_global_cue_still_routes_global(glyph):
    assert plan_retrieval(f"th{glyph}emes").effective_mode is RetrievalMode.GLOBAL
    assert plan_retrieval(f"те{glyph}мы").effective_mode is RetrievalMode.GLOBAL


@pytest.mark.parametrize("glyph", BLANKS)
def test_glyph_inside_drift_cue_still_routes_drift(glyph):
    assert plan_retrieval(f"wh{glyph}y").effective_mode is RetrievalMode.DRIFT


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_glyph_only_query_rejected(glyph):
    with pytest.raises(ValueError, match="query is empty"):
        plan_retrieval(glyph)
    with pytest.raises(ValueError, match="query is empty"):
        plan_retrieval(glyph * 3, "local")


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_glyph_reason_rejected(glyph):
    with pytest.raises(ValueError, match="reason"):
        RetrievalPlan(RetrievalMode.LOCAL, RetrievalMode.LOCAL,
                      True, True, True, False, 0.0, 1.0, glyph)
    with pytest.raises(ValueError, match="reason"):
        RetrievalPlan(RetrievalMode.LOCAL, RetrievalMode.LOCAL,
                      True, True, True, False, 0.0, 1.0, f"ok{glyph}")


def test_visible_neighbours_stay_legal():
    # Lost sign / real notehead are visible glyphs, not blanks: a query
    # carrying one is a real (LOCAL) query, and a reason may carry one.
    assert plan_retrieval(LOST_SIGN).effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("\U0001d158").effective_mode is RetrievalMode.LOCAL
    plan = RetrievalPlan(RetrievalMode.LOCAL, RetrievalMode.LOCAL,
                         True, True, True, False, 0.0, 1.0, f"ok{LOST_SIGN}")
    assert plan.reason == f"ok{LOST_SIGN}"
    # Combining accent is visible content, never dropped into a cue.
    assert plan_retrieval("cafe\u0301").effective_mode is RetrievalMode.LOCAL
    assert plan_retrieval("themes").effective_mode is RetrievalMode.GLOBAL
