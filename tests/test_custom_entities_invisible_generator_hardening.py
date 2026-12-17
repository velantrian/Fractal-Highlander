"""Invisible identity twins and unbounded iterables in custom entities.

Probed 2026-12-15: "owner" + private-use/unassigned/braille-blank/
object-replacement/Hangul-filler/combining-grapheme-joiner suffixes
passed _identity, minting visually identical twin entities, and list
dedupe kept both twins as separate edges. A name made only of a
combining mark passed min_length with no visible identity. And a
generator for a list field was consumed whole by pydantic before the
200-item cap ran: an endless generator hung validation.
"""

import itertools

import pytest
from pydantic import ValidationError

from core.custom_entities import L3Summary, ProjectEntity, TeamEntity

INVISIBLE_SUFFIXES = [
    "\ue000",  # private use (Co)
    "\u0378",  # unassigned (Cn)
    "\u2800",  # braille blank
    "\ufffc",  # object replacement
    "\u3164",  # Hangul filler
    "\uffa0",  # halfwidth Hangul filler
    "\u115f",  # Hangul choseong filler
    "\u034f",  # combining grapheme joiner
    "\u17b4",  # Khmer inherent aq
]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_invisible_suffix_twin_refused(suffix):
    with pytest.raises(ValidationError):
        ProjectEntity(name=f"owner{suffix}")
    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", owner=f"owner{suffix}")
    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", components=[f"core{suffix}"])
    with pytest.raises(ValidationError):
        L3Summary(summary_text="s", group_id=f"group{suffix}")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="t", members=[f"member{suffix}"], focus="f")


def test_invisible_only_and_mark_only_names_refused():
    for name in ("\ue000", "\u0301", "---", "\u2800"):
        with pytest.raises(ValidationError):
            ProjectEntity(name=name)


def test_honest_names_still_legal():
    assert ProjectEntity(name="Velantrim Велан").name == "Velantrim Велан"
    assert ProjectEntity(name="café").name == "café"
    assert ProjectEntity(name="🚀 Rocket").name == "🚀 Rocket"
    assert ProjectEntity(name="A/B testing").name == "A/B testing"
    assert ProjectEntity(name="ok", components=["core", "Core"]).components == ["core"]


def test_endless_generator_refused_bounded():
    consumed = 0

    def endless():
        nonlocal consumed
        for i in itertools.count():
            consumed += 1
            yield str(i)

    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", components=endless())
    assert consumed <= 201


def test_short_generator_and_set_still_validate():
    project = ProjectEntity(name="ok", components=(x for x in ["a", "b", "a"]))
    assert list(project.components) == ["a", "b"]
    project = ProjectEntity(name="ok", components={"only"})
    assert list(project.components) == ["only"]
    with pytest.raises(ValidationError):
        ProjectEntity(name="ok", components={str(i) for i in range(500)})


def test_non_list_iterable_field_still_type_error():
    with pytest.raises(ValidationError):
        ProjectEntity(name=(x for x in ["a"]))
