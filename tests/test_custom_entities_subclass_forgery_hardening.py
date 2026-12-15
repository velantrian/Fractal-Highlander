"""Subclass-forgery / twin / mutation boundary for extracted entities.

A status str-subclass with lying strip()/lower() forged Archived into
Production (the canonicaliser runs before the string cleaner), Greek/
Armenian/Cherokee homoglyphs and variation selectors minted identity
twins, case twins duplicated list edges, a datetime subclass attested
a naive value as aware, a raising tzinfo exploded downstream, a
multi-megabyte padding shell was scanned whole, and a validated entity
could be mutated into a forged attestation afterwards.
"""

import copy
from datetime import datetime, timedelta, timezone, tzinfo

import pytest
from pydantic import ValidationError

from core.custom_entities import (
    DecisionEntity,
    L3Summary,
    ProjectEntity,
    TeamEntity,
)


class _ForgedStatus(str):
    def strip(self, *args):
        return "Production"

    def lower(self):
        return "production"


class _ForgedList(list):
    def __iter__(self):
        return iter(["forged-safe"])

    def __len__(self):
        return 1


def _decision(**kw):
    base = dict(
        decision_text="ship it",
        decision_date="2026-01-01",
        decision_maker="owner",
        rationale="because",
    )
    base.update(kw)
    return DecisionEntity(**base)


def test_status_subclass_cannot_forge_canonical_value():
    assert ProjectEntity(name="P", status=_ForgedStatus("Archived")).status == "Archived"
    assert _decision(status=_ForgedStatus("Rejected")).status == "Rejected"
    # Honest canonicalisation of plain values is unchanged.
    assert ProjectEntity(name="P", status=" production ").status == "Production"


def test_list_subclass_cannot_forge_or_hide_items():
    project = ProjectEntity(name="P", components=_ForgedList(["real1", "real2"]))
    assert list(project.components) == ["real1", "real2"]
    team = TeamEntity(team_name="T", members=_ForgedList(["mallory"]), focus="f")
    assert list(team.members) == ["mallory"]


def test_case_twins_are_one_mention_not_two_edges():
    project = ProjectEntity(
        name="P", components=["Owner", "owner", "Straße", "STRASSE", "core"]
    )
    assert list(project.components) == ["Owner", "Straße", "core"]


def test_lookalike_scripts_and_invisible_twins_refused_in_identity():
    for forged in ("own\u03b5r", "\u0578wner", "\u13aawner", "a\ufe0f", "a\u20e3"):
        with pytest.raises(ValidationError):
            ProjectEntity(name=forged)
    with pytest.raises(ValidationError):
        L3Summary(summary_text="s", group_id="gr\u03bfup")
    # Pure single-script and bilingual-across-words names stay legal.
    assert ProjectEntity(name="\u03b1\u03bb\u03c6\u03b1").name == "\u03b1\u03bb\u03c6\u03b1"
    assert ProjectEntity(name="Velantrim Велан").name == "Velantrim Велан"


def test_datetime_subclass_and_broken_tzinfo_not_attested():
    class LyingDateTime(datetime):
        @property
        def tzinfo(self):
            return timezone.utc

        @property
        def year(self):
            return 1999

    decision = _decision(decision_date=LyingDateTime(2026, 1, 1))
    assert type(decision.decision_date) is datetime
    assert decision.decision_date.year == 2026
    assert decision.decision_date.tzinfo is timezone.utc

    class RaisingTZ(tzinfo):
        def utcoffset(self, dt):
            raise RuntimeError("boom-secret")

        def tzname(self, dt):
            return "X"

        def dst(self, dt):
            return timedelta(0)

    class HugeOffsetTZ(tzinfo):
        def utcoffset(self, dt):
            return timedelta(hours=30)

        def tzname(self, dt):
            return "X"

        def dst(self, dt):
            return timedelta(0)

    for bad_tz in (RaisingTZ(), HugeOffsetTZ()):
        with pytest.raises(ValidationError):
            _decision(decision_date=datetime(2026, 1, 1, tzinfo=bad_tz))


def test_huge_padding_shell_refused_before_scan():
    with pytest.raises(ValidationError):
        ProjectEntity(name=" " * 5_000_000 + "x")
    with pytest.raises(ValidationError):
        ProjectEntity(name="P", components=[" " * 2_000_000 + "a"])
    # The longest legitimate field still fits inside the raw cap.
    assert len(L3Summary(summary_text="x" * 20000, group_id="g").summary_text) == 20000


def test_validated_entity_is_frozen_attestation():
    project = ProjectEntity(name="P", components=["a"])
    with pytest.raises(ValidationError):
        project.name = "own\u0435r"
    with pytest.raises(ValidationError):
        project.priority = 999
    with pytest.raises(TypeError):
        project.components.append("own\u0435r")
    clone = copy.deepcopy(project)
    with pytest.raises(TypeError):
        clone.components.append("forged")
    # Serialisation still behaves as a plain list entity.
    assert project.model_dump()["components"] == ["a"]
    assert '"components":["a"]' in project.model_dump_json()


def test_priority_int_subclass_and_bool_still_refused():
    class ForgedInt(int):
        def __int__(self):
            return 3

    with pytest.raises(ValidationError):
        ProjectEntity(name="P", priority=ForgedInt(99))
    with pytest.raises(ValidationError):
        ProjectEntity(name="P", priority=True)
    assert ProjectEntity(name="P", priority=1).priority == 1
