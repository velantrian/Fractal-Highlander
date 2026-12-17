"""Observer phantom essence: punctuation/combining-only text attested
gist, goal, label, contradiction, question and evidence as real.
Invisible glyphs were already refused; visible-base was missing."""
import pytest

from core.observer import (Contradiction, EssenceState, IndexEntry,
                           ObserverContext, ObserverPlan, ObserverPlanner)

PHANTOMS = ["...", "///", "---", "***", "\u0301", "\u0301\u0300", "?!"]


def _state(**kw):
    base = dict(owner="velan", scope="personal", gist="memory gist",
                goal="goal text",
                index=(IndexEntry("e1", "memory", "memory place",
                                  ("memory",)),))
    base.update(kw)
    return EssenceState(**base)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_gist_and_goal_refused(phantom):
    with pytest.raises(ValueError):
        _state(gist=phantom)
    with pytest.raises(ValueError):
        _state(goal=phantom)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_label_and_source_ref_refused(phantom):
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", phantom, ("memory",))
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "label", ("memory",), phantom)


@pytest.mark.parametrize("phantom", ["---", "***", "___"])
def test_phantom_id_refused(phantom):
    with pytest.raises(ValueError):
        IndexEntry(phantom, "memory", "label")
    with pytest.raises(ValueError):
        _state(owner=phantom)


def test_phantom_contradiction_refused():
    with pytest.raises(ValueError):
        Contradiction("...", ("yes", "no"))
    with pytest.raises(ValueError):  # phantom positions dropped -> <2
        Contradiction("topic", ("...", "///"))
    with pytest.raises(ValueError):
        Contradiction("topic", ("\u0301", "\u0300"))
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes", "no"), decided_by="...")


def test_phantom_items_dropped_not_attested():
    st = _state(open_questions=("...", "real question?"),
                provenance=("///", "notion page"))
    assert st.open_questions == ("real question?",)
    assert st.provenance == ("notion page",)
    entry = IndexEntry("e1", "memory", "label", ("...", "memory"))
    assert entry.keywords == ("memory",)


def test_phantom_question_and_reason_refused():
    with pytest.raises(ValueError):
        ObserverPlan("...", ("e1",), (), ("verifier",), 100, "planned")
    with pytest.raises(ValueError):
        ObserverPlan("q?", (), (), ("verifier",), 0, "unknown", "...")
    with pytest.raises(ValueError):
        ObserverPlanner().plan("...", _state())
    with pytest.raises(ValueError):
        ObserverPlanner().plan("\u0301", _state())


def test_phantom_evidence_is_missing_not_ok():
    plan = ObserverPlanner().plan("memory?", _state())
    for phantom in PHANTOMS:
        ctx = ObserverPlanner().apply(plan, {"e1": phantom})
        assert ctx.status == "unknown"
        assert ctx.selected_ids == ()
        assert ctx.omitted_ids == ("e1",)


def test_phantom_context_block_refused():
    text = "[e1] ..."
    with pytest.raises(ValueError):
        ObserverContext(text, ("e1",), (), len(text), "ok")
    text = "[e1] \u0301\u0301"
    with pytest.raises(ValueError):
        ObserverContext(text, ("e1",), (), len(text), "ok")


def test_legit_visible_text_kept():
    st = _state(gist="🌿 café", goal="Велан цель",
                open_questions=("Что дальше?",))
    assert st.gist == "🌿 café"
    plan = ObserverPlanner().plan("memory?", _state())
    ctx = ObserverPlanner().apply(plan, {"e1": "café 🌿 evidence"})
    assert ctx.status == "ok"
    # punctuation header tail with inspectable continuation stays
    ctx = ObserverPlanner().apply(plan, {"e1": "...\nreal evidence"})
    assert ctx.status == "ok"
