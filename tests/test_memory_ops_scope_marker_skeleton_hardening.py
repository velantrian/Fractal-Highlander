"""MemoryOps twin scopes + trust-marker skeleton evasions.

Probed 2026-12-16: ``_resolve_scopes`` deduped exact spellings only,
so one search could fan out into two visually indistinguishable
namespaces ("l1"/"I1", "O0"/"00", all-Cyrillic "асе" beside Latin
"ace", "log1"/"logl", case twins) whose results nobody can tell
apart in logs or UI -- the collision config group ids already refuse.
And ``_canon_marker`` folded Cyrillic homoglyphs but not Greek
alpha/tau or same-script 0/1/I, so "chαt_turn", "chaτ_turn" and
"chat_l0g" evaded chat classification and could mint correction
authority / a «Память» label for the assistant segment.

Fix mirrors Observer/access_gate/config/gateway skeleton identity
(cross-script homoglyphs, upper folded before casefold, l/I/1 and
O/0; S/5, Z/2, B/8, rn/m, cl/d stay distinct): twin scopes in one
request are refused fail-closed (exact duplicates still dedupe, a
single twin-shaped scope stays legal), and a marker whose skeleton
equals a known chat marker canonicalises to that marker, while
honest non-chat markers stay verbatim.
"""
from unittest.mock import Mock

import pytest

from core.memory_ops import MemoryOps, _canon_marker


def _ops():
    return MemoryOps(Mock(), "owner")


TWIN_SCOPE_PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("log1", "logl"), ("data_o", "data_0"),
    ("B1", "В1"), ("H1", "Η1"), ("M1", "Μ1"), ("Z1", "Ζ1"),
    ("Personal", "personal"),  # case twin
]


@pytest.mark.parametrize("a,b", TWIN_SCOPE_PAIRS)
def test_visual_twin_scopes_refused(a, b):
    with pytest.raises(ValueError, match="twin"):
        _ops()._resolve_scopes([a, b])


@pytest.mark.parametrize("a,b", TWIN_SCOPE_PAIRS)
def test_visual_twin_scopes_refused_any_order(a, b):
    with pytest.raises(ValueError, match="twin"):
        _ops()._resolve_scopes(["knowledge", b, a])


def test_exact_duplicate_and_singleton_scopes_stay_legal():
    ops = _ops()
    assert ops._resolve_scopes(["personal", "personal"]) == \
        ops._resolve_scopes(["personal"])
    assert ops._resolve_scopes(["l1"]) == ["l1"]
    assert ops._resolve_scopes(["s5", "55", "z2", "22", "b8", "88"]) == \
        ["s5", "55", "z2", "22", "b8", "88"]
    assert ops._resolve_scopes(None)  # defaults unaffected


@pytest.mark.parametrize("value,want", [
    ("chαt_turn", "chat_turn"),      # Greek alpha
    ("chaτ_turn", "chat_turn"),      # Greek tau
    ("CHΑT_TURN", "chat_turn"),      # Greek capital alpha
    ("chat_l0g", "chat_log"),        # 0 for o
    ("chat_1og", "chat_log"),        # 1 for l
    ("chat_Iog", "chat_log"),        # capital I for l
    ("chat_iog", "chat_log"),        # i for l
    ("chаt_turn", "chat_turn"),      # Cyrillic control (already folded)
    ("chat_turn", "chat_turn"),
    ("chat_summary", "chat_summary"),
    ("chat", "chat"),
])
def test_marker_skeleton_evasions_classify_as_chat(value, want):
    assert _canon_marker(value) == want


@pytest.mark.parametrize("value,want", [
    # Страж probe 2026-12-16: separator respellings beyond - . / space
    ("chat:turn", "chat_turn"), ("chat|turn", "chat_turn"),
    ("chat\\turn", "chat_turn"), ("chat~turn", "chat_turn"),
    ("chat—turn", "chat_turn"), ("chat·turn", "chat_turn"),
    ("chat‐turn", "chat_turn"),   # U+2010 hyphen twin
    ("chat⁄turn", "chat_turn"),   # fraction slash
    ("chat_ turn", "chat_turn"),  # mixed separator run
    ("chat_-turn", "chat_turn"), ("chat_.turn", "chat_turn"),
    ("chat\tturn", "chat_turn"),  # invisible separator
    ("chatturn", "chat_turn"),    # no separator
    ("chatTurn", "chat_turn"), ("chatlog", "chat_log"),
    ("chatsummary", "chat_summary"),
    # Strong cross-script glyph twins (marker fold only)
    ("cհat_turn", "chat_turn"),   # Armenian հ = h
    ("chat_lօg", "chat_log"),     # Armenian օ = o
    ("chat_sսmmary", "chat_summary"),  # Armenian ս = u
    ("chⲁt_turn", "chat_turn"),   # Coptic ⲁ = a
    ("ⲥhat_turn", "chat_turn"),   # Coptic ⲥ = c
    ("chat_lⲟg", "chat_log"),     # Coptic ⲟ = o
    ("chat_loɡ", "chat_log"),     # script g
    ("chat_ӏog", "chat_log"),     # palochka = l
    ("chat_suммary", "chat_summary"),  # Cyrillic м = m
    ("chaт_turn", "chat_turn"),   # Cyrillic т = t
])
def test_marker_separator_and_glyph_evasions_classify_as_chat(value, want):
    assert _canon_marker(value) == want


@pytest.mark.parametrize("value", [
    "knowledge", "version1", "episode", "ingest", "log", "turn",
    "chatter", "chatty", "summary",
])
def test_honest_non_chat_markers_stay_verbatim(value):
    assert _canon_marker(value) == value
