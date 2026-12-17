"""Phantom prose / Mc-virama twins in custom entities.

Identity fields already demanded a visible base, but prose attested
"...", a braille blank or combining marks alone as a description,
decision, rationale, focus or summary; Mc viramas (render as nothing
after a base letter) minted invisible twins in identity and prose.
"""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from core.custom_entities import (
    DecisionEntity,
    L3Summary,
    ProjectEntity,
    TeamEntity,
    TechnicalConceptEntity,
)

PHANTOMS = ["...", "///", "---", "\u2800", "\u0301\u0301", "\ue000", "$", "___"]
VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
           "\U0001134d", "\U000116b6", "\U0001193d"]


def _decision(**kw):
    base = dict(decision_text="ship it",
                decision_date=datetime.now(timezone.utc),
                decision_maker="Велан", rationale="because")
    base.update(kw)
    return DecisionEntity(**base)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_phantom_prose_refused_everywhere(phantom):
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(name="X", description=phantom)
    with pytest.raises(ValidationError):
        TeamEntity(team_name="T", members=["A"], focus=phantom)
    with pytest.raises(ValidationError):
        L3Summary(summary_text=phantom, group_id="g")
    with pytest.raises(ValidationError):
        _decision(decision_text=phantom)
    with pytest.raises(ValidationError):
        _decision(rationale=phantom)


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_refused_identity_and_prose(virama):
    with pytest.raises(ValidationError):
        ProjectEntity(name=f"owner{virama}")
    with pytest.raises(ValidationError):
        ProjectEntity(name="X", owner=f"owner{virama}")
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(name="X", description=f"real{virama} text")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="T", members=[f"member{virama}"], focus="f")


@pytest.mark.parametrize("blank", ["\u2800", "\u3164", "\ufffc", "\ue000", "\ufdd0"])
def test_invisible_inside_real_prose_refused(blank):
    with pytest.raises(ValidationError):
        L3Summary(summary_text=f"real{blank} summary", group_id="g")


def test_honest_prose_stays_legal():
    assert TechnicalConceptEntity(
        name="X", description="café ☀️ 42 — graph memory").description
    assert TeamEntity(team_name="T", members=["Велан"],
                      focus="память и provenance").focus
    assert L3Summary(summary_text="итог: 450 ответов, $100",
                     group_id="g").summary_text
    assert _decision(decision_text="ship it 🚀").decision_text
    # Devanagari Mc vowel sign is visible and legitimate.
    assert TechnicalConceptEntity(name="X", description="किताब").description
