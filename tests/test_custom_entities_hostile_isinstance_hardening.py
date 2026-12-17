"""Hardening: hostile __class__ vs custom_entities classification gates.

Every isinstance site in core/custom_entities consulted __class__: a
hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped entity validation verbatim with its secret via
name/owner/status/components/item/priority, the text/identity/prose/
list/canonical helpers and a tzinfo offset (probe HOLES=56/84,
2026-12-17), and __class__=str/list spoofs crashed raw TypeError in
the base-class reads. Classification is by real type now; honest
subclasses still pass and are read through the base class, forged
__class__ spoofs attest nothing and are refused cleanly.
"""
from datetime import datetime, tzinfo

import pytest
from pydantic import ValidationError

from core.custom_entities import (
    DecisionEntity,
    ProjectEntity,
    _canonical,
    _check_raw_items,
    _clean_list,
    _clean_text,
    _identity,
    _prose,
)

SECRET = "SECRET_LEAK_XYZ"


class _Custom(BaseException):
    pass


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit, _Custom]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize(
    "make",
    [
        lambda h: ProjectEntity(name=h),
        lambda h: ProjectEntity(name="P", owner=h),
        lambda h: ProjectEntity(name="P", status=h),
        lambda h: ProjectEntity(name="P", components=h),
        lambda h: ProjectEntity(name="P", components=[h]),
        lambda h: ProjectEntity(name="P", priority=h),
    ],
)
def test_hostile_class_entity_fields_refused_cleanly(exc, make):
    with pytest.raises(ValidationError) as caught:
        make(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_helpers_attest_nothing(exc):
    hostile = _hostile(exc)
    # Helpers return the unreadable value untouched (pydantic then
    # refuses it) or refuse with a clean ValueError — never the
    # hostile exception itself.
    assert _clean_text(hostile) is hostile
    assert _identity(hostile) is hostile
    assert _prose(hostile) is hostile
    assert _canonical(hostile, ("Active",)) is hostile
    assert _check_raw_items([hostile]) is None
    with pytest.raises(ValueError, match="list field must be a list"):
        _clean_list(hostile)
    with pytest.raises(ValueError, match="list items must be strings"):
        _clean_list([hostile])


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_tz_offset_refused_cleanly(exc):
    class TZ(tzinfo):
        def utcoffset(self, dt):
            return _hostile(exc)

    with pytest.raises(ValidationError) as caught:
        DecisionEntity(
            decision_text="D",
            decision_date=datetime(2026, 1, 1, tzinfo=TZ()),
            decision_maker="M",
            rationale="R",
        )
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, list, tuple, set, bytes, dict, int])
def test_class_spoof_attests_nothing(cls):
    with pytest.raises(ValidationError):
        ProjectEntity(name=_spoof(cls))
    with pytest.raises(ValidationError):
        ProjectEntity(name="P", components=_spoof(cls))


def test_stateful_class_flip_attests_nothing():
    class Flip:
        def __init__(self):
            self.calls = 0

        @property
        def __class__(self):
            self.calls += 1
            return str if self.calls % 2 else int

    with pytest.raises(ValidationError):
        ProjectEntity(name=Flip())


def test_honest_values_and_subclasses_unchanged():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    entity = ProjectEntity(
        name=MyStr("Proj"),
        components=MyList([MyStr("a"), "A", "b"]),
        status=" production ",
    )
    assert entity.model_dump() == {
        "name": "Proj",
        "status": "Production",
        "components": ["a", "b"],
        "owner": "Unknown",
        "priority": 3,
    }
    # Bytes are still refused as not-text, sets still materialise.
    with pytest.raises(ValidationError):
        ProjectEntity(name=b"Proj")
    assert ProjectEntity(name="P", components={"x"}).components == ["x"]
