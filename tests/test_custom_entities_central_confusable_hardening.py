"""Entity identity guard must use the central confusable registry.

custom_entities kept its own six-script name scan (Latin/Cyrillic/Greek/
Armenian/Georgian/Cherokee), so twins from every script the central
registry later learned -- Coptic, Lisu, Osage, Deseret, Runic, Tifinagh,
Warang Citi, Vai, Bamum, Miao, Canadian, IPA/small-capital Latin
look-alikes -- attested as separate owners/projects/members beside the
honest spelling ("ⲟwner", "ɑdmin", "velꓮn" beside "owner"/"admin"/
"velan", probed 2026-12-16). Pure single-script words and bilingual
names across separate words stay legal, as do human names whose
combining marks are real orthography (Hebrew points, Arabic harakat).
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

TWINS = [
    "ⲟwner",        # Coptic small o
    "ɑdmin",        # Latin alpha (IPA look-alike)
    "admᴏn",        # small capital o
    "velꓮn",        # Lisu A
    "vel\U000104c2n",  # Osage
    "nⵔt",          # Tifinagh
    "pᛁanned",      # Runic isaz
    "vel\U000118c8n",  # Warang Citi
    "aᑲove",        # Canadian
    "ownеr",        # Cyrillic e (already refused, stays refused)
    "οwner",        # Greek omicron (already refused)
]


@pytest.mark.parametrize("twin", TWINS)
def test_project_name_owner_components_refuse_central_twins(twin):
    for kwargs in (
        {"name": twin},
        {"name": "Honest", "owner": twin},
        {"name": "Honest", "components": [twin]},
        {"name": "Honest", "components": ["owner", twin]},
    ):
        with pytest.raises(ValidationError):
            ProjectEntity(**kwargs)


@pytest.mark.parametrize("twin", TWINS)
def test_other_identity_fields_refuse_central_twins(twin):
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(name=twin, description="real description")
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(
            name="Honest", description="real description",
            related_concepts=[twin])
    with pytest.raises(ValidationError):
        DecisionEntity(
            decision_text="ship it", decision_date="2026-12-16T00:00:00Z",
            decision_maker=twin, rationale="because")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="Honest", members=[twin], focus="work")
    with pytest.raises(ValidationError):
        TeamEntity(team_name=twin, members=["Velan"], focus="work")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="Honest", members=["Velan"], focus="work",
                   communication_tool=twin)
    with pytest.raises(ValidationError):
        L3Summary(summary_text="real summary", group_id=twin)
    with pytest.raises(ValidationError):
        L3Summary(summary_text="real summary", group_id="group-1",
                  consolidated_from=[twin])


def test_honest_names_stay_legal():
    # Pure single-script words in any one alphabet, bilingual names
    # across separate words, and real combining-mark orthography.
    for name in (
        "owner", "Велан", "Velan Велан", "ⲁⲗⲫⲁ", "Straße",
        "שָׁלוֹם", "مُحَمَّد", "Café", "Project-42", "$100",
    ):
        entity = ProjectEntity(name=name, owner=name, components=[name])
        assert entity.name == name
