"""Observer Mc-virama / currency-phantom hardening.

The 9 Mc viramas / musical stems render as nothing but were absent from
_INVISIBLE_RE: "fact"+virama attested a twin gist, "yes" vs
"yes"+virama counted as two contradiction positions, and a twin
question/keyword/provenance stood beside the honest spelling.  Ids were
refused only accidentally, via mixed-script.  A bare currency sign
("$"/"€"/"£", category Sc) attested a phantom owner, gist, label,
question and evidence block because the visible base was LNS.
"""
import pytest

from core.observer import (Contradiction, EssenceState, IndexEntry,
                           ObserverContext, ObserverPlan, ObserverPlanner)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
CURRENCY = ["$", "€", "£"]


def _state(**kw):
    base = dict(owner="velan", scope="personal", gist="memory gist",
                goal="goal text",
                index=(IndexEntry("e1", "memory", "memory place",
                                  ("memory",)),))
    base.update(kw)
    return EssenceState(**base)


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_gist_goal_label_refused(virama):
    with pytest.raises(ValueError):
        _state(gist="fact" + virama)
    with pytest.raises(ValueError):
        _state(goal="goal" + virama)
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "label" + virama)
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "label", ("memory",), "ref" + virama)


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_ids_refused(virama):
    with pytest.raises(ValueError):
        _state(owner="velan" + virama)
    with pytest.raises(ValueError):
        _state(scope="personal" + virama)
    with pytest.raises(ValueError):
        IndexEntry("e1" + virama, "memory", "label")


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_is_not_a_second_position_or_item(virama):
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes", "yes" + virama))
    with pytest.raises(ValueError):
        _state(open_questions=("what?", "what?" + virama))
    with pytest.raises(ValueError):
        _state(provenance=("notion", "notion" + virama))
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "label", ("memory", "memory" + virama))


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_question_reason_evidence_refused(virama):
    with pytest.raises(ValueError):
        ObserverPlan("q?" + virama, ("e1",), (), ("verifier",), 100,
                     "planned")
    with pytest.raises(ValueError):
        ObserverPlan("q?", (), (), ("verifier",), 0, "unknown",
                     "reason" + virama)
    text = "[e1] fact" + virama
    with pytest.raises(ValueError):
        ObserverContext(text, ("e1",), (), len(text), "ok")
    plan = ObserverPlanner().plan("memory?", _state())
    # Poisoned evidence is omitted as missing (2026-12-16: one bad
    # line must not crash apply and lose every good line); it is
    # never rendered or attested.
    ctx = ObserverPlanner().apply(plan, {"e1": "evidence" + virama})
    assert ctx.selected_ids == () and ctx.omitted_ids == ("e1",)
    assert ctx.status == "unknown" and virama not in ctx.text


@pytest.mark.parametrize("phantom", CURRENCY)
def test_currency_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _state(gist=phantom)
    with pytest.raises(ValueError):
        _state(goal=phantom)
    with pytest.raises(ValueError):
        _state(owner=phantom)
    with pytest.raises(ValueError):
        _state(scope=phantom)
    with pytest.raises(ValueError):
        IndexEntry(phantom, "memory", "label")
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", phantom)
    with pytest.raises(ValueError):
        ObserverPlan(phantom, ("e1",), (), ("verifier",), 100, "planned")
    text = f"[e1] {phantom}"
    with pytest.raises(ValueError):
        ObserverContext(text, ("e1",), (), len(text), "ok")


@pytest.mark.parametrize("phantom", CURRENCY)
def test_currency_phantom_items_dropped_not_attested(phantom):
    st = _state(open_questions=(phantom, "real question?"),
                provenance=(phantom, "notion page"))
    assert st.open_questions == ("real question?",)
    assert st.provenance == ("notion page",)
    entry = IndexEntry("e1", "memory", "label", (phantom, "memory"))
    assert entry.keywords == ("memory",)
    with pytest.raises(ValueError):  # phantom position dropped -> <2
        Contradiction("topic", ("yes", phantom))
    plan = ObserverPlanner().plan("memory?", _state())
    ctx = ObserverPlanner().apply(plan, {"e1": phantom})
    assert ctx.status == "unknown"
    assert ctx.selected_ids == ()
    assert ctx.omitted_ids == ("e1",)


def test_legit_visible_text_kept():
    st = _state(gist="$100 budget 🌿", goal="Велан café цель")
    assert st.gist == "$100 budget 🌿"
    assert _state(gist="का gist").gist == "का gist"  # visible Mc U+093E
    assert _state(gist="☀").gist == "☀"
    entry = IndexEntry("e1", "memory", "🧠 memory", ("memory",))
    assert entry.label == "🧠 memory"
    plan = ObserverPlanner().plan("memory?", _state())
    ctx = ObserverPlanner().apply(plan, {"e1": "$100 café evidence"})
    assert ctx.status == "ok"
