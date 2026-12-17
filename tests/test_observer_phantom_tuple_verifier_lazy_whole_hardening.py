"""Phantom-only text tuples + lazy whole-evidence normalise (2026-12-16).

Red probe (Strazh): provenance=("---","***") / keywords=("...","///")
silently became (), indistinguishable from "none supplied"; the
literal verifier normalised the whole evidence unconditionally
(~21-23% of confirm path) although only the proper-name check uses it.
"""
import pytest

import core.answer_verifier as av
from core.adaptive_answer import AnswerStatus
from core.observer import EssenceState, IndexEntry


def _state(**over):
    base = dict(owner="velan", scope="test", gist="memory graph",
                goal="find memory",
                index=(IndexEntry("e1", "memory", "memory place",
                                  ("memory",), "doc1"),))
    base.update(over)
    return EssenceState(**base)


@pytest.mark.parametrize("over", [
    {"provenance": ("---", "***")},
    {"open_questions": ("...",)},
    {"index": (IndexEntry("e1", "memory", "memory place",
                          ("memory",), "doc1"),),
     "provenance": ("///",)},
])
def test_phantom_only_state_fields_refused(over):
    with pytest.raises(ValueError):
        _state(**over)


def test_phantom_only_keywords_refused():
    with pytest.raises(ValueError):
        IndexEntry("e1", "memory", "memory place", ("...", "///"), "doc1")


def test_mixed_phantom_and_real_still_drops_only_phantom():
    state = _state(provenance=("///", "notion page"),
                   open_questions=("...", "real question?"))
    assert state.provenance == ("notion page",)
    assert state.open_questions == ("real question?",)


def test_empty_tuple_stays_empty():
    state = _state(provenance=(), open_questions=())
    assert state.provenance == ()
    assert state.open_questions == ()


def _counting_normalise(monkeypatch):
    calls = []
    real = av._normalise

    def wrapper(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(av, "_normalise", wrapper)
    return calls


EVIDENCE = ("первая строка про город и погоду\n"
            "канон — 450 ответов.\n"
            "третья строка без чисел")


def test_name_free_answer_never_normalises_whole_evidence(monkeypatch):
    calls = _counting_normalise(monkeypatch)
    # Lowercase: sentence-initial "Канон" counts as a proper name and
    # legitimately takes the whole-evidence name check.
    status, _, _ = av.verify_against_evidence(
        "канон — 450 ответов.", EVIDENCE)
    assert status is AnswerStatus.CONFIRMED
    assert EVIDENCE not in calls


def test_named_answer_still_checks_names_against_whole(monkeypatch):
    calls = _counting_normalise(monkeypatch)
    evidence = "Велан живёт в Гамбурге, в каноне 450 ответов."
    status, _, _ = av.verify_against_evidence(
        "Велан в Гамбурге, канон — 450 ответов.", evidence)
    assert status is AnswerStatus.CONFIRMED
    assert evidence in calls


def test_invented_name_still_refused():
    with pytest.raises(ValueError, match="proper name"):
        av.verify_against_evidence(
            "Канон — 450 ответов. Он живёт в Берлине.",
            "Велан живёт в Гамбурге, в каноне 450 ответов.")
