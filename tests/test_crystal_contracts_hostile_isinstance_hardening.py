"""Hardening: hostile __class__ vs plan_with_budget gate (2026-12-17).

isinstance(steps, (str, bytes, dict)) consulted __class__, so a hostile
property raising KeyboardInterrupt/SystemExit/custom BaseException
escaped verbatim with its secret before the guarded list() (probe
HOLES=4/15 x2). Classification is by real type now; a hostile or
spoofed __class__ fails closed with a clean ValueError, real
str/bytes/dict subclasses stay rejected, honest iterables still plan.
"""
import pytest

from core.crystal_titan_mentaury_contracts import PlanStep, plan_with_budget

SECRET = "SECRET-0729"


class _Custom(BaseException):
    pass


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)

        def __iter__(self):
            return iter([PlanStep("x", 1, 1, 0.5)])

    return H()


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_hostile_class_fails_closed_clean(exc):
    with pytest.raises(ValueError) as caught:
        plan_with_budget(_hostile(exc), 2)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("spoof", [str, list, dict, tuple])
def test_spoofed_class_fails_closed(spoof):
    class Spoof:
        @property
        def __class__(self):
            return spoof

        def __iter__(self):
            return iter([PlanStep("x", 1, 1, 0.5)])

    with pytest.raises(ValueError):
        plan_with_budget(Spoof(), 2)


class _S(str):
    pass


class _D(dict):
    pass


class _B(bytes):
    pass


@pytest.mark.parametrize(
    "bad", ["steps", b"steps", {"x": 1}, _S("steps"), _D(x=1),
            _B(b"s"), None, 42])
def test_real_containers_still_rejected(bad):
    with pytest.raises(ValueError):
        plan_with_budget(bad, 2)


@pytest.mark.parametrize("make", [list, tuple, iter])
def test_honest_iterables_still_plan(make):
    sel, spent, skip = plan_with_budget(
        make([PlanStep("x", 1, 1, 0.5)]), 2)
    assert [s.name for s in sel] == ["x"] and spent == 1 and skip == ()


def test_hostile_iter_still_fails_closed():
    class H:
        def __iter__(self):
            raise _Custom(SECRET)

    with pytest.raises(ValueError) as caught:
        plan_with_budget(H(), 2)
    assert SECRET not in str(caught.value)


# Subclass refusal must not render a forged/hostile class name: the raw
# cls.__name__ let a dynamic subclass name with a newline forge a log
# record, and a metaclass __name__ descriptor raising KeyboardInterrupt
# leaked its secret verbatim through all three contracts (probe 6/6,
# 2026-12-17). safe_type_name attests only an identifier-shaped name.
from core.crystal_titan_mentaury_contracts import ActiveDoubt, SpanProvenance

_CONTRACTS = [SpanProvenance, PlanStep, ActiveDoubt]


@pytest.mark.parametrize("base", _CONTRACTS)
def test_subclass_refusal_forged_name_collapses(base):
    with pytest.raises(TypeError) as caught:
        type("X\nFAKE LOG RECORD", (base,), {})
    msg = str(caught.value)
    assert "FAKE LOG RECORD" not in msg and "\n" not in msg
    assert msg == "object contract is not subclassable"


@pytest.mark.parametrize("base", _CONTRACTS)
@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_subclass_refusal_hostile_name_descriptor(base, exc):
    class Meta(type):
        @property
        def __name__(cls):
            raise exc(SECRET)

    with pytest.raises(TypeError) as caught:
        Meta("Y", (base,), {})
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("base", _CONTRACTS)
def test_subclass_refusal_honest_name_kept(base):
    with pytest.raises(TypeError) as caught:
        type("HonestSub", (base,), {})
    assert str(caught.value) == "HonestSub contract is not subclassable"
