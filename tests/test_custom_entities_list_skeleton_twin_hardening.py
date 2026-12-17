"""Visual-twin items inside one extracted entity list (2026-12-16).

Components ["l1", "I1"], ["O0", "00"], ["ace", Cyrillic "асе"] or
related concepts ["Ox", Cyrillic "Ох"] attested two visually
identical components/members/concepts as two graph edges: the
within-item mixed-script check cannot see across items and the list
dedupe key was casefold alone. Twins now dedupe first-wins, exactly
like case twins; the stored item stays verbatim.
"""
import pytest

from core.custom_entities import (DecisionEntity, L3Summary, ProjectEntity,
                                  TeamEntity, TechnicalConceptEntity)
from datetime import datetime, timezone


@pytest.mark.parametrize("pair", [
    ("l1", "I1"), ("l1", "11"), ("O0", "00"), ("o1", "01"),
    ("a", "а"), ("ace", "асе"), ("e1", "е1"), ("Ox", "Ох"),
    ("і1", "11"), ("ο0", "00"), ("Owner", "owner"),
])
def test_component_twins_dedupe_first_wins(pair):
    project = ProjectEntity(name="P", components=[pair[0], pair[1]])
    assert list(project.components) == [pair[0]]


def test_member_and_related_and_dependency_and_source_twins_dedupe():
    team = TeamEntity(team_name="T", members=["l1", "I1", "Велан"],
                      focus="f")
    assert list(team.members) == ["l1", "Велан"]
    concept = TechnicalConceptEntity(
        name="C", description="d", related_concepts=["Ox", "Ох"])
    assert list(concept.related_concepts) == ["Ox"]
    decision = DecisionEntity(
        decision_text="d", decision_date=datetime.now(timezone.utc),
        decision_maker="m", rationale="r", dependencies=["e1", "е1"])
    assert list(decision.dependencies) == ["e1"]
    summary = L3Summary(summary_text="s", consolidated_from=["O0", "00"],
                        group_id="g")
    assert list(summary.consolidated_from) == ["O0"]


def test_honest_distinct_items_stay():
    project = ProjectEntity(
        name="P",
        components=["core", "graph", "Велан", "S5", "Z2", "B8",
                    "rn", "m", "cl", "d", "l1"])
    assert list(project.components) == [
        "core", "graph", "Велан", "S5", "Z2", "B8",
        "rn", "m", "cl", "d", "l1"]
