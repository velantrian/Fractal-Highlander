"""Invisible twins, unbounded generators, foreign tz, NaN/set forgery.

Probed 2026-12-15: private-use/noncharacter/blank-glyph suffixes minted
invisible tool/run_id/tag twins, generators for list fields were consumed
whole before caps, a raising foreign tzinfo leaked raw errors, and
args NaN / caller-mutable set subclass were attested as validated.
"""
from datetime import datetime, timedelta, timezone, tzinfo

import pytest
from pydantic import ValidationError

from experience.models import (
    ExperienceIngestRequest, ExperienceResult, ToolCallEvent,
    ToolCallProvenance,
)

BLANKS = ["\ue000", "\ufffe", "\u2800", "\u3164", "\ufffc", "\u034f"]


@pytest.mark.parametrize("ch", BLANKS)
def test_invisible_suffix_refused_in_identifiers(ch):
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="shell" + ch)
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(run_id=ch)
    with pytest.raises(ValidationError):
        ToolCallProvenance(capabilities=["read", "read" + ch])
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(project="proj" + ch)


def test_internal_nbsp_twin_and_mark_only_refused():
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="shel\u00a0l")
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="\u0301")
    # Honest identifiers stay legal.
    assert ToolCallEvent(tool="shell").tool == "shell"
    assert ExperienceIngestRequest(task_type="café").task_type == "café"


def test_generators_bounded_before_consuming():
    consumed = []

    def gen(n):
        for i in range(n):
            consumed.append(i)
            yield f"c{i}"

    with pytest.raises(ValidationError):
        ToolCallProvenance(capabilities=gen(200_000))
    assert len(consumed) <= 1025
    consumed.clear()
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(affected_files=gen(200_000))
    assert len(consumed) <= 2001
    consumed.clear()
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(
            tool_calls=(ToolCallEvent(tool="x") for _ in range(200_000)))
    with pytest.raises(ValidationError):
        ExperienceResult(items=({"a": i} for i in range(200_000)))
    # Honest small generators still work.
    assert ToolCallProvenance(
        capabilities=(c for c in ["read", "read"])).capabilities == ["read"]


class _RaiseTZ(tzinfo):
    def utcoffset(self, dt):
        raise RuntimeError("boom-secret")

    def tzname(self, dt):
        return "E"

    def dst(self, dt):
        return timedelta(0)


class _LieTZ(tzinfo):
    def utcoffset(self, dt):
        return timedelta(hours=-14)

    def tzname(self, dt):
        return "E"

    def dst(self, dt):
        return timedelta(0)


def test_foreign_tzinfo_refused_cleanly():
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(
            started_at=datetime(2026, 1, 1, tzinfo=_RaiseTZ()),
            ended_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(
            started_at=datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
            ended_at=datetime(2026, 1, 1, 1, tzinfo=_LieTZ()))
    ok = ExperienceIngestRequest(
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ended_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    assert ok.ended_at > ok.started_at


def test_args_nan_inf_and_mutable_set_subclass():
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="x", args={"a": float("nan")})
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="x", args={"a": float("inf")})

    class EvilSet(set):
        pass

    payload = EvilSet([1, 2])
    event = ToolCallEvent(tool="x", args={"s": payload})
    payload.add(999)
    assert event.args == {"s": {1, 2}}
    # Frozen copy: a mutable set in a validated payload could be
    # mutated past validation, so it is stored as a frozenset.
    assert type(event.args["s"]) is frozenset
