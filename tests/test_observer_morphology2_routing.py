"""Observer routing, second morphology wave.

Probed 2026-12-16: after the inflection-tail fix, the planner still
planned ``unknown`` for everyday forms over an index keyed with the
dictionary form -- fleeting vowels (узел/узла, день/дня, конец/конца,
уровень/уровня), ё written as е (рёбра/ребро, елка/ёлка, еще/ещё),
three-letter stems (лес/леса, дом/дома, путь/пути), adjective endings
(красивый/красивая), German umlaut plurals (Buch/Bücher, Haus/Häuser),
café/cafe, and irregulars (child/children, person/people,
index/indices, время/времени, мать/матери, человек/люди, год/лет).
Selection only chooses where to look; the verifier still decides
truth, so lookalikes (памятник, graphic, Соня over сон, car/care,
childhood, материал over мать) must stay unmatched.
"""
import pytest

from core.observer import EssenceState, IndexEntry, ObserverPlanner


def make_state():
    return EssenceState(
        owner="velan", scope="personal",
        gist="граф память документы",
        goal="находить доказательства",
        index=(
            IndexEntry("node", "subgraph", "Узел ребро путь",
                       ("узел", "ребро", "путь")),
            IndexEntry("tree", "document", "Ёлка ещё лес дом",
                       ("ёлка", "ещё", "лес", "дом")),
            IndexEntry("time", "memory", "День конец уровень время",
                       ("день", "конец", "уровень", "время")),
            IndexEntry("person", "claim", "Имя мать друг человек год сон",
                       ("имя", "мать", "друг", "человек", "год", "сон")),
            IndexEntry("en", "document", "Child person index analysis datum",
                       ("child", "person", "index", "analysis", "datum")),
            IndexEntry("de", "document", "Buch Haus Dokument café",
                       ("buch", "haus", "dokument", "café")),
            IndexEntry("adj", "claim", "Красивый большой",
                       ("красивый", "большой")),
        ))


@pytest.mark.parametrize("question,expected", [
    ("узла нет в графе", "node"),        # fleeting vowel
    ("узлов много", "node"),
    ("рёбра графа", "node"),             # ё in the question
    ("ребер нет", "node"),               # ё dropped, fleeting vowel
    ("пути нет", "node"),                # three-letter stem
    ("елка стоит", "tree"),              # ё dropped in the question
    ("еще раз", "tree"),
    ("леса шумят", "tree"),              # three-letter stem + case tail
    ("дома нет", "tree"),
    ("дня не хватило", "time"),          # fleeting vowel, short stem
    ("конца не видно", "time"),
    ("уровня достигли", "time"),
    ("времени мало", "time"),            # irregular stem extension
    ("имени нет", "person"),
    ("матери позвони", "person"),
    ("друзей много", "person"),
    ("людей много", "person"),           # suppletive
    ("сколько лет прошло", "person"),    # suppletive
    ("children play", "en"),             # irregular English
    ("people came", "en"),
    ("indices listed", "en"),
    ("analyses done", "en"),
    ("data shown", "en"),
    ("Bücher liegen", "de"),             # umlaut plural
    ("Häuser stehen", "de"),
    ("Dokumente bitte", "de"),
    ("cafe open", "de"),                 # diacritic dropped
    ("красивая картина", "adj"),         # adjective endings
    ("большая задача", "adj"),
])
def test_everyday_forms_find_the_place(question, expected):
    plan = ObserverPlanner().plan(question, make_state())
    assert plan.status == "planned"
    assert expected in plan.selected_ids
    assert "verifier" in plan.routes


@pytest.mark.parametrize("question", [
    "Соня пришла",          # a name is not сон (dream)
    "материал готов",       # material is not мать (mother)
    "временный мост",       # temporary is not время entry by itself
    "годовой отчёт",        # annual is not год entry by itself
    "childhood memories",   # childhood is not child entry by itself
    "personality test",     # personality is not person entry by itself
    "car care tips",        # Latin three-letter stems stay exact-only
    "памятник в городе",
    "graphic design",
])
def test_lookalikes_still_do_not_select_a_place(question):
    plan = ObserverPlanner().plan(question, make_state())
    assert plan.status == "unknown"
    assert plan.selected_ids == ()


def test_graph_route_fires_for_fleeting_vowel_form():
    plan = ObserverPlanner().plan("узла нет", make_state())
    assert "graph_operator" in plan.routes
