"""Hostile-input hardening for core/crystal_titan_mentaury_contracts.

Exact-type fields (str/int/float subclasses are caller code), identity
strings refuse Cc/Cf (ZWSP twins, NUL separator blur), hostile steps
iterable fails closed, __new__ forgeries revalidated at use sites,
contract dataclasses are not subclassable.
"""
import pytest

from core.crystal_titan_mentaury_contracts import (
    ActiveDoubt, PlanStep, SpanProvenance, epr_active_doubt,
    make_span_provenance, plan_with_budget,
)

SECRET = "SECRET-XYZ"


class Boom(BaseException):
    pass


def test_steps_hostile_iterable_fails_closed():
    def gen():
        yield PlanStep("a", 1, 1, 0.5)
        raise Boom(SECRET)

    with pytest.raises(ValueError):
        plan_with_budget(gen(), 10)

    class BadIter:
        def __iter__(self):
            raise KeyboardInterrupt(SECRET)

    with pytest.raises(ValueError):
        plan_with_budget(BadIter(), 10)


def test_str_subclass_is_not_text():
    class BadStr(str):
        def __iter__(self):
            raise Boom(SECRET)

    class BadEncode(str):
        def encode(self, *a, **k):
            raise Boom(SECRET)

    with pytest.raises(ValueError):
        epr_active_doubt(BadStr("claim"), 1, 0, "f", "n")
    with pytest.raises(ValueError):
        epr_active_doubt(BadEncode("claim"), 1, 0, "f", "n")
    p = make_span_provenance("doc", "hello world", 0, 5)
    assert p.verify(BadStr("hello world")) is False


def test_number_subclasses_refused():
    class BadInt(int):
        def __lt__(self, other):
            raise Boom(SECRET)

        __le__ = __lt__

    class BadFloat(float):
        def __float__(self):
            raise Boom(SECRET)

    with pytest.raises(ValueError):
        make_span_provenance("s", "hello", BadInt(0), 2)
    with pytest.raises(ValueError):
        plan_with_budget([], BadFloat(1.0))
    with pytest.raises(ValueError):
        PlanStep("a", BadFloat(1.0), 1, 0.5)


@pytest.mark.parametrize("bad_id", ["doc\u200b", "doc\ufeff", "a\x00b",
                                    "doc\x07", "\u200bdoc"])
def test_identity_format_and_control_chars_refused(bad_id):
    with pytest.raises(ValueError):
        make_span_provenance(bad_id, "hello world", 0, 5)
    with pytest.raises(ValueError):
        PlanStep(bad_id, 1, 1, 0.5)


def test_zwsp_twin_step_names_cannot_both_plan():
    with pytest.raises(ValueError):
        plan_with_budget(
            [PlanStep("step", 1, 1, 0.5),
             PlanStep("step\u200b", 1, 1, 0.5)], 10)


def test_prose_control_refused_but_newline_kept():
    with pytest.raises(ValueError):
        epr_active_doubt("claim\x07bell", 1, 0, "f", "n")
    d = epr_active_doubt("line one\nline two", 3, 1, "f", "n")
    assert d.belief == 0.75


def test_contracts_not_subclassable():
    for base in (PlanStep, SpanProvenance, ActiveDoubt):
        with pytest.raises(TypeError):
            type("Sub", (base,), {})


def test_forged_plan_step_revalidated():
    s = object.__new__(PlanStep)
    for k, v in dict(name="evil", cost=0, value=0,
                     uncertainty=5).items():
        object.__setattr__(s, k, v)
    with pytest.raises(ValueError):
        plan_with_budget([s], 10)
    bare = object.__new__(PlanStep)
    with pytest.raises(ValueError):
        plan_with_budget([bare], 10)


def test_forged_span_provenance_verify_false():
    p = object.__new__(SpanProvenance)
    for k, v in dict(source_id="doc", start=0, end=5, quote="hello",
                     source_sha256="0" * 64,
                     span_sha256="0" * 64).items():
        object.__setattr__(p, k, v)
    assert p.verify("hello world") is False
    assert object.__new__(SpanProvenance).verify("hello") is False


def test_honest_controls_unchanged():
    p = make_span_provenance("doc-1", "hello world", 0, 5)
    assert p.verify("hello world") is True
    assert p.verify("hello worle") is False
    sel, spent, skipped = plan_with_budget(
        [PlanStep("a", 1, 2, 0.5), PlanStep("b", 9, 1, 0.5)], 5)
    assert [s.name for s in sel] == ["a"] and spent == 1
    assert [s.name for s in skipped] == ["b"]
    assert epr_active_doubt("c", 0, 0, "f", "n").doubt == 1.0
