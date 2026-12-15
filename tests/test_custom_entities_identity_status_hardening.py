"""Identity/status boundary for extracted entities.

Invented statuses were free text (documented enums lost), identity fields
accepted newline/Zl and within-word Cyrillic/Latin homoglyph twins, and a
team could have zero members. Multiline prose and bilingual names across
separate words stay legal.
"""

import pytest
from pydantic import ValidationError

from core.custom_entities import (
    DecisionEntity,
    L3Summary,
    ProjectEntity,
    TeamEntity,
    TechnicalConceptEntity,
)

CYR_E = "е"  # Cyrillic small ie, homoglyph of Latin e


def _decision(**kw):
    base = dict(
        decision_text="ship it",
        decision_date="2026-01-01",
        decision_maker="owner",
        rationale="because",
    )
    base.update(kw)
    return DecisionEntity(**base)


def test_invented_statuses_refused_documented_canonicalised():
    with pytest.raises(ValidationError):
        _decision(status="ApprovedByGod")
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(
            name="n", description="d", implementation_status="InProductionTrustMe"
        )
    assert _decision(status=" pending-review ").status == "Pending-Review"
    assert _decision().status == "Active"
    concept = TechnicalConceptEntity(
        name="n", description="d", implementation_status="prototype"
    )
    assert concept.implementation_status == "Prototype"


def test_identity_fields_single_line_no_homoglyph_twin():
    for make in (
        lambda: ProjectEntity(name="Al\npha"),
        lambda: ProjectEntity(name="Al\u2028pha"),
        lambda: ProjectEntity(name="Al\u2029pha"),
        lambda: ProjectEntity(name=f"Own{CYR_E}r"),
        lambda: ProjectEntity(name="ok", owner="a\tb"),
        lambda: ProjectEntity(name="ok", components=[f"own{CYR_E}r"]),
        lambda: _decision(decision_maker="a\nb"),
        lambda: TeamEntity(team_name="t\nx", members=["a"], focus="f"),
        lambda: L3Summary(summary_text="s", group_id="gr\noup"),
    ):
        with pytest.raises(ValidationError):
            make()


def test_team_needs_a_member():
    with pytest.raises(ValidationError):
        TeamEntity(team_name="t", members=[], focus="f")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="t", members=["", "  "], focus="f")
    assert TeamEntity(team_name="t", members=["a", "a"], focus="f").members == ["a"]


def test_legitimate_text_and_bilingual_names_kept():
    # Multiline prose is not identity: newlines survive.
    concept = TechnicalConceptEntity(name="n", description="line one\nline two")
    assert concept.description == "line one\nline two"
    assert _decision(decision_text="a\nb").decision_text == "a\nb"
    assert L3Summary(summary_text="a\nb", group_id="g").summary_text == "a\nb"
    # Zl in prose folds to a plain newline instead of forging a line.
    assert L3Summary(summary_text="a\u2028b", group_id="g").summary_text == "a\nb"
    # Cyrillic and Latin in separate words is a bilingual name, not a twin.
    assert ProjectEntity(name="Velantrim Велан").name == "Velantrim Велан"
    assert ProjectEntity(name="Велан").name == "Велан"
    # Empty owner/tool fallbacks unchanged.
    assert ProjectEntity(name="n", owner="   ").owner == "Unknown"
    team = TeamEntity(team_name="t", members=["a"], focus="f", communication_tool=" ")
    assert team.communication_tool is None
