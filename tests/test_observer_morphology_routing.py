"""Observer routing: inflected forms and short content tokens.

Probed 2026-12-16: exact-token matching planned ``unknown`` for
"Что в памяти?", "документов", "documents", "memories" over an index
keyed память/документ/document/memory, and dropped every token under
three characters, so "Что такое ИИ?" / "What is AI?" never looked at
an entry literally keyed ИИ/AI.  The fix matches a shared stem of at
least four characters when both remaining tails are known inflections
(памятник/graphic/memorial must stay unmatched) and keeps two-letter
content tokens while dropping two-letter function words.  Selection
only chooses where to look; the verifier still decides truth.
"""
import pytest

from core.observer import EssenceState, IndexEntry, ObserverPlanner


def make_state():
    return EssenceState(
        owner="velan", scope="personal",
        gist="память и документы проекта",
        goal="находить доказательства",
        index=(
            IndexEntry("mem", "memory", "Эпизодическая память",
                       ("память", "эпизод", "memory")),
            IndexEntry("doc", "document", "Документ источник",
                       ("документ", "источник", "document")),
            IndexEntry("ai", "claim", "ИИ агент", ("ИИ", "AI", "v6")),
            IndexEntry("graph", "subgraph", "Graph route",
                       ("graph", "route")),
        ))


@pytest.mark.parametrize("question,expected,route", [
    ("Что в памяти?", "mem", "memory"),
    ("Покажи документов список", "doc", "document"),
    ("источника нет", "doc", "document"),
    ("эпизодов много", "mem", "memory"),
    ("documents please", "doc", "document"),
    ("memories please", "mem", "memory"),
    ("routes and graphs", "graph", "graph_operator"),
    ("Что такое ИИ?", "ai", "claim"),
    ("что такое ии", "ai", "claim"),
    ("What is AI?", "ai", "claim"),
    ("версия v6 какая?", "ai", "claim"),
    ("память", "mem", "memory"),
    ("документ", "doc", "document"),
])
def test_inflected_and_short_questions_find_the_place(question, expected,
                                                      route):
    plan = ObserverPlanner().plan(question, make_state())
    assert plan.status == "planned"
    assert expected in plan.selected_ids
    assert route in plan.routes
    assert "verifier" in plan.routes


@pytest.mark.parametrize("question", [
    "памятник в городе",       # monument is not memory
    "graphic design",          # graphic is not graph
    "memorial day",            # memorial is not memory
    "документальный фильм",    # documentary is not a document entry
    "Что на столе?",           # two-letter function words select nothing
    "Quantum chromodynamics lattice",
])
def test_lookalike_words_do_not_select_a_place(question):
    plan = ObserverPlanner().plan(question, make_state())
    assert plan.status == "unknown"
    assert plan.selected_ids == ()


def test_question_hits_still_dominate_essence_tiebreak():
    # Essence mentions память/документы; a document question must not
    # be buried under the memory entry by essence affinity.
    plan = ObserverPlanner().plan("документов", make_state())
    assert plan.selected_ids[0] == "doc"
