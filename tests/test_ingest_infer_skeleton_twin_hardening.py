"""Skeleton-twin source descriptions must not misroute personal memory.

Probe 2026-12-17: «persоnal» (Cyrillic о), «persona1», «pérsonal» and
9 more respellings passed _clean_label (source_description is a free
bilingual label) but missed every routing token in _infer_memory_type,
so personal material was filed into the knowledge group. Routing now
folds source tokens, stems and head-sample keywords through the central
identity skeleton + accent fold; stored text stays verbatim.
"""
import pytest

from knowledge.ingest import _clean_label, _infer_memory_type

NEUTRAL = "neutral content here"


@pytest.mark.parametrize("source,want", [
    ("pers\u043enal diary", "personal"),       # Cyrillic о
    ("persona1 diary", "personal"),            # l -> 1
    ("personaI diary", "personal"),            # l -> I
    ("p\u00e9rsonal diary", "personal"),       # precomposed accent
    ("person\u0430l diary", "personal"),       # Cyrillic а
    ("\u0440ersonal diary", "personal"),       # Cyrillic р
    ("pr\u043eject notes", "project"),
    ("pr0ject notes", "project"),
    ("experienc\u0435 notes", "experience"),   # Cyrillic е
    ("exper1ence notes", "experience"),
    ("\u043f\u0440o\u0435\u043a\u0442", "project"),   # Latin o in проект
    ("o\u043f\u044b\u0442", "experience"),            # Latin o in опыт
    ("\u043b\u0438\u0447\u043d\u043ee", "personal"),  # Latin e in личное
])
def test_twin_source_routes_like_honest(source, want):
    # The respelling is a legal free label; routing must still see it.
    assert _clean_label(source, "source_description") == source
    assert _infer_memory_type(NEUTRAL, source) == want


@pytest.mark.parametrize("source,want", [
    ("personal diary", "personal"),
    ("project notes", "project"),
    ("experience notes", "experience"),
    ("PERSONAL", "personal"),
    ("\u041f\u0420\u041e\u0415\u041a\u0422", "project"),      # ПРОЕКТ
    ("\u043b\u0438\u0447\u043d\u043e\u0435", "personal"),     # личное
    ("\u043b\u0438\u0447\u043d\u043e\u0441\u0442\u044c", "knowledge"),  # личность
    ("unpersonal notes", "knowledge"),
    ("impersonal notes", "knowledge"),
    ("cafe notes", "knowledge"),
    ("burn bum notes", "knowledge"),
    ("s5 ss notes", "knowledge"),
])
def test_honest_controls_unchanged(source, want):
    assert _infer_memory_type(NEUTRAL, source) == want


def test_combining_accent_source_routes_if_called_directly():
    # _clean_label refuses the decomposed spelling before routing in the
    # real path (NFKC twin); the heuristic itself must not misroute it.
    with pytest.raises(ValueError):
        _clean_label("perso\u0301nal diary", "source_description")
    assert _infer_memory_type(NEUTRAL, "perso\u0301nal diary") == "personal"


def test_twin_keywords_in_text_count():
    # Latin o / Cyrillic с twins of personal keywords in the text head.
    assert _infer_memory_type("\u043co\u044f c\u0435\u043c\u044c\u044f",
                              "notes") == "personal"


def test_honest_text_routing_preserved():
    assert _infer_memory_type("\u043c\u043e\u044f \u0441\u0435\u043c\u044c\u044f",
                              "notes") == "personal"
    assert _infer_memory_type("\u043a\u043e\u0434 \u0438 \u043a\u043e\u043c\u043c\u0438\u0442",
                              "notes") == "project"
    assert _infer_memory_type("\u043e\u0448\u0438\u0431\u043a\u0430 \u0438 \u0443\u0440\u043e\u043a",
                              "notes") == "experience"
    assert _infer_memory_type("\u043d\u0435\u0439\u0442\u0440\u0430\u043b\u044c\u043d\u044b\u0439",
                              "notes") == "knowledge"


def test_honest_keyword_in_tail_still_routes():
    text = "x" * 200_000 + " \u043c\u043e\u044f \u0441\u0435\u043c\u044c\u044f"
    assert _infer_memory_type(text, "notes") == "personal"
