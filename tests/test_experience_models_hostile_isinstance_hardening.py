"""Hostile __class__ hardening for experience/models.py (2026-12-17).

A hostile __class__ property raised KeyboardInterrupt/SystemExit with
a secret verbatim out of every validator (35 raw isinstance sites),
a __class__ spoof crashed base-class reads with raw TypeError or was
attested as a real bool, and pass-through hostile objects leaked the
secret into stderr via pydantic's ABC isinstance checks. Real
subclasses must keep working, read via the base class.
"""
from datetime import datetime, timedelta, timezone, tzinfo

import pytest
from pydantic import ValidationError

from experience import models as m

SECRET = "SECRET-EXPERIENCE-MODELS"
PD = dict(max_nodes=100, max_depth=8, max_str=1000, max_total_str=10000)


def hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H()


def spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


@pytest.mark.parametrize("exc", EXCS)
def test_helpers_refuse_hostile_class_hook(exc):
    h = lambda: hostile(exc)
    for fn in (
        lambda: m._reject_bool(h(), "q"),
        lambda: m._bounded_list(h(), "f", 10),
        lambda: m._bounded_iterable(h(), "f", 10),
        lambda: m._freeze(h()),
        lambda: m._plain_data(h(), "f", **PD),
        lambda: m._plain_data([h()], "f", **PD),
        lambda: m._plain_data({"k": h()}, "f", **PD),
        lambda: m._plain_data({h(): 1}, "f", **PD),
        lambda: m._clean_identifier(h(), "f"),
        lambda: m._clean_name(h(), "f"),
        lambda: m._clean_prose(h(), "f"),
        lambda: m._clean_tag_list(h(), "f"),
        lambda: m._clean_tag_list([h()], "f"),
    ):
        with pytest.raises(ValueError) as caught:
            fn()
        assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_models_refuse_hostile_class_hook(exc, capsys):
    h = lambda: hostile(exc)
    for fn in (
        lambda: m.ToolCallEvent(tool=h()),
        lambda: m.ToolCallEvent(tool="t", args=h()),
        lambda: m.ToolCallEvent(tool="t", stdout=h()),
        lambda: m.ExperienceIngestRequest(task_type=h()),
        lambda: m.ExperienceIngestRequest(stack=h()),
        lambda: m.ExperienceIngestRequest(affected_files=[h()]),
        lambda: m.ExperienceIngestRequest(quality_score=h()),
        lambda: m.ExperienceIngestRequest(status=h()),
        lambda: m.ExperienceIngestRequest(started_at=h()),
        lambda: m.ExperienceIngestRequest(provenance=h()),
        lambda: m.ExperienceIngestRequest(tool_calls=[h()]),
        lambda: m.ExperienceIngestRequest(tool_calls=[
            {"tool": "t", "provenance": {"capabilities": [h()]}}]),
        lambda: m.ExperienceResult(items=h()),
        lambda: m.ExperienceResult(items=[h()]),
        lambda: m.ToolCallProvenance(capabilities=h()),
    ):
        with pytest.raises(ValidationError) as caught:
            fn()
        assert SECRET not in str(caught.value)
    # Pydantic's ABC isinstance checks must never see the hostile
    # object: the raised secret used to land in stderr verbatim.
    assert SECRET not in capsys.readouterr().err


@pytest.mark.parametrize(
    "cls", [str, dict, list, tuple, set, frozenset, int, float, bool, bytes])
def test_spoofed_class_refused_cleanly(cls):
    with pytest.raises(ValueError):
        m._plain_data(spoof(cls), "f", **PD)
    with pytest.raises(ValueError):
        m._bounded_list(spoof(cls), "f", 10)
    with pytest.raises(ValueError):
        m._freeze(spoof(cls))
    with pytest.raises(ValueError):
        m._clean_identifier(spoof(cls), "f")


def test_spoofed_bool_not_attested():
    with pytest.raises(ValidationError):
        m.ExperienceIngestRequest(quality_score=spoof(bool))
    with pytest.raises(ValidationError):
        m.ToolCallEvent(tool="t", args=spoof(dict))
    with pytest.raises(ValidationError):
        m.ExperienceResult(items=spoof(list))


def test_hostile_subclass_hooks_read_via_base():
    class HostileIterSet(set):
        def __iter__(self):
            raise KeyboardInterrupt(SECRET)
    assert m._freeze(HostileIterSet({1, 2})) == frozenset({1, 2})

    class HostileLtInt(int):
        def __lt__(self, other):
            raise KeyboardInterrupt(SECRET)
        __gt__ = __lt__
    plain = m._plain_data(HostileLtInt(5), "f", **PD)
    assert plain == 5 and type(plain) is int


def test_hostile_and_spoofed_tzinfo_refused():
    class HostileTz(tzinfo):
        @property
        def __class__(self):
            raise KeyboardInterrupt(SECRET)
        def utcoffset(self, dt):
            return timedelta(0)
    with pytest.raises(ValidationError) as caught:
        m.ExperienceIngestRequest(
            started_at=datetime(2026, 1, 1, tzinfo=HostileTz()))
    assert SECRET not in str(caught.value)

    class SpoofTz(tzinfo):
        @property
        def __class__(self):
            return timezone
        def utcoffset(self, dt):
            raise KeyboardInterrupt(SECRET)
    with pytest.raises(ValidationError) as caught:
        m.ExperienceIngestRequest(
            started_at=datetime(2026, 1, 1, tzinfo=SpoofTz()),
            ended_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    assert SECRET not in str(caught.value)


def test_datetime_subclass_normalised_to_plain():
    class HostileStamp(datetime):
        @property
        def tzinfo(self):
            raise KeyboardInterrupt(SECRET)
    request = m.ExperienceIngestRequest(
        started_at=HostileStamp(2026, 1, 1, tzinfo=timezone.utc),
        ended_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    assert type(request.started_at) is datetime
    assert request.started_at == datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_honest_subclasses_still_work():
    class MyStr(str):
        def strip(self, *args):
            return "forged"
    class MyList(list):
        def __iter__(self):
            return iter(["forged"])
    class MyDict(dict):
        def items(self):
            return [("forged", 1)]
    assert m._clean_identifier(MyStr(" shell "), "f") == "shell"
    assert m._bounded_list(MyList(["a", "b"]), "f", 10) == ["a", "b"]
    assert dict(m._plain_data(MyDict(k="v"), "f", **PD)) == {"k": "v"}
    assert m._plain_data(True, "f", **PD) is True
    request = m.ExperienceIngestRequest(
        task_type="shell", stack={"a": [1, "x"]},
        affected_files=["f.py"], quality_score=0.5,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ended_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
    assert request.task_type == "shell"
