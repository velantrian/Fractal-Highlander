"""Hardening: hostile __class__ vs graphrag_policy mode gates.

isinstance(mode, RetrievalMode) in _coerce_mode and
isinstance(getattr(self, name), RetrievalMode) in
RetrievalPlan.__post_init__ consulted __class__, so a hostile property
raising KeyboardInterrupt/SystemExit/custom BaseException escaped
verbatim with its secret through plan_retrieval, and a
__class__=RetrievalMode spoof was returned as the mode (raw
AttributeError on .value) or crashed raw with KeyError on the canonical
plan lookup (probe HOLES=19/21 x2, 2026-12-17). Classification is by
real type now; an Enum with members cannot be subclassed, so honest
modes are unaffected.
"""
import pytest

from core.graphrag_policy import (
    RetrievalMode, RetrievalPlan, _coerce_mode, plan_retrieval)

SECRET = "hostile-class-secret"


class _Custom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, RuntimeError, _Custom]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        __class__ = cls
    return S()


def _plan(requested, effective):
    return RetrievalPlan(
        requested, effective, True, True, True, False, 0.0, 1.0,
        "probe_reason")


@pytest.mark.parametrize("exc", EXCS)
def test_plan_retrieval_hostile_mode_refused_cleanly(exc):
    with pytest.raises(TypeError) as caught:
        plan_retrieval("hello world", _hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_coerce_mode_hostile_refused_cleanly(exc):
    with pytest.raises(TypeError) as caught:
        _coerce_mode(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("field", ["requested", "effective"])
def test_retrieval_plan_hostile_mode_refused_cleanly(exc, field):
    args = (_hostile(exc), RetrievalMode.LOCAL) if field == "requested" \
        else (RetrievalMode.LOCAL, _hostile(exc))
    with pytest.raises(TypeError) as caught:
        _plan(*args)
    assert SECRET not in str(caught.value)


def test_spoofed_mode_is_not_a_mode():
    with pytest.raises(TypeError):
        plan_retrieval("hello world", _spoof(RetrievalMode))
    with pytest.raises(TypeError):
        _coerce_mode(_spoof(RetrievalMode))
    with pytest.raises(TypeError):
        _plan(_spoof(RetrievalMode), RetrievalMode.LOCAL)
    with pytest.raises(TypeError):
        _plan(RetrievalMode.LOCAL, _spoof(RetrievalMode))
    with pytest.raises(TypeError):
        plan_retrieval("hello world", _spoof(str))


def test_honest_controls_unchanged():
    assert _coerce_mode(RetrievalMode.GLOBAL) is RetrievalMode.GLOBAL
    assert _coerce_mode("drift") is RetrievalMode.DRIFT
    assert _coerce_mode(None) is RetrievalMode.AUTO
    assert plan_retrieval(
        "hello world", RetrievalMode.LOCAL).effective_mode \
        is RetrievalMode.LOCAL
    assert plan_retrieval(
        "hello world", "global").effective_mode is RetrievalMode.GLOBAL
    plan = _plan(RetrievalMode.AUTO, RetrievalMode.LOCAL)
    assert plan.requested_mode is RetrievalMode.AUTO
    assert plan.effective_mode is RetrievalMode.LOCAL
