"""BaseException source mirror in custom entities (2026-12-17 probe).

The bounded iterable materialisation and the tzinfo.utcoffset check
caught only Exception, so a hostile generator/__iter__/tzinfo raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with its (possibly secret-bearing) message -- the same mirror closed
in core/datetime_utils, core/derived_graph and core/memory_doctor.
Sync surfaces only: no await point, no genuine cancellation swallowed.
"""

from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from core.custom_entities import DecisionEntity, ProjectEntity

SECRET = "SECRET-XYZ"


class _Evil(BaseException):
    pass


def _exceptions():
    return [KeyboardInterrupt(SECRET), SystemExit(SECRET), _Evil(SECRET)]


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_generator_mid_stream_baseexception_clean(exc):
    def gen():
        yield "ok"
        raise exc

    with pytest.raises(ValueError) as caught:
        ProjectEntity(name="P", components=gen())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_hostile_iter_baseexception_clean(exc):
    class Hostile:
        def __iter__(self):
            raise exc

    with pytest.raises(ValueError) as caught:
        ProjectEntity(name="P", components=Hostile())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_hostile_tzinfo_baseexception_clean(exc):
    class BadTZ(tzinfo):
        def utcoffset(self, dt):
            raise exc

        def dst(self, dt):
            return timedelta(0)

        def tzname(self, dt):
            return "X"

    with pytest.raises(ValueError) as caught:
        DecisionEntity(
            decision_text="Do it",
            rationale="Because reasons",
            decision_maker="Velan",
            decision_date=datetime(2026, 1, 1, tzinfo=BadTZ()),
        )
    assert SECRET not in str(caught.value)


def test_honest_controls_unchanged():
    assert list(ProjectEntity(name="P", components=["a", "b"]).components) == ["a", "b"]
    assert list(ProjectEntity(name="P", components=(x for x in ["a"])).components) == ["a"]
    decision = DecisionEntity(
        decision_text="Do it",
        rationale="Because reasons",
        decision_maker="Velan",
        decision_date=datetime(2026, 1, 1),
    )
    assert decision.decision_date.tzinfo is timezone.utc
