"""Hardening: planted module globals / forged fields vs crystal contracts.

Reassigning module globals (_HEX64, hashlib, math, unicodedata,
safe_type_name, _text, _num, _bound_source_hash, the contract classes)
or mutating shared-module attributes must attest nothing, leak no
hostile BaseException secret, and refuse no honest path: internal code
consults only import-time sealed references. PlanStep.voi and
ActiveDoubt.needs_check revalidate fields, so __new__ forgeries fail
closed. Probe 2026-12-17: HOLES=34/42 pre-fix, 0/42 after.
"""
import hashlib
import math
import unicodedata

import pytest

import core.crystal_titan_mentaury_contracts as m
from core.crystal_titan_mentaury_contracts import (
    ActiveDoubt, PlanStep, SpanProvenance, epr_active_doubt,
    make_span_provenance, plan_with_budget,
)

SECRET = "SECRET-LEAK-1105"
SRC = "alpha beta gamma"
SPAN_HASH = hashlib.sha256(b"beta").hexdigest()
SRC_HASH = hashlib.sha256(b"doc1\x00" + SRC.encode()).hexdigest()


def span(source_sha=SRC_HASH, span_sha=SPAN_HASH):
    return SpanProvenance("doc1", 6, 10, "beta", source_sha, span_sha)


class FakeHash:
    def __init__(self, digest):
        self._d = digest

    def hexdigest(self):
        return self._d


class FakeHashlib:
    @staticmethod
    def sha256(data=b""):
        return FakeHash("f" * 64)


class FakeMath:
    inf = 0.0

    @staticmethod
    def isfinite(v):
        return True

    @staticmethod
    def isinf(v):
        return False


class FakeUnicode:
    @staticmethod
    def category(ch):
        return "Lu"


def raising(*args, **kwargs):
    raise KeyboardInterrupt(SECRET)


# --- planted registries / stdlib module globals ---------------------------

def test_planted_hex64_always_match_attests_nothing(monkeypatch):
    class AlwaysMatch:
        def fullmatch(self, s):
            return True

    monkeypatch.setattr(m, "_HEX64", AlwaysMatch())
    with pytest.raises(ValueError):
        span(source_sha="XYZ-not-hex")
    assert span().verify(SRC)


def test_planted_hex64_raising_honest_path_clean(monkeypatch):
    class RaisingMatch:
        def fullmatch(self, s):
            raise KeyboardInterrupt(SECRET)

    monkeypatch.setattr(m, "_HEX64", RaisingMatch())
    assert span().verify(SRC)


def test_planted_hashlib_attests_nothing(monkeypatch):
    monkeypatch.setattr(m, "hashlib", FakeHashlib)
    with pytest.raises(ValueError):
        span(span_sha="f" * 64)
    forged = object.__new__(SpanProvenance)
    for k, v in dict(source_id="doc1", start=6, end=10, quote="beta",
                     source_sha256="f" * 64,
                     span_sha256="f" * 64).items():
        object.__setattr__(forged, k, v)
    assert forged.verify("alpha beta XXXX") is False
    assert span().verify(SRC)


def test_planted_hashlib_raising_honest_path_clean(monkeypatch):
    class RaisingHashlib:
        sha256 = staticmethod(raising)

    monkeypatch.setattr(m, "hashlib", RaisingHashlib)
    assert make_span_provenance("doc1", SRC, 6, 10).verify(SRC)


def test_shared_hashlib_attr_mutation_inert(monkeypatch):
    monkeypatch.setattr(hashlib, "sha256",
                        lambda data=b"": FakeHash("f" * 64))
    with pytest.raises(ValueError):
        span(span_sha="f" * 64)


def test_planted_math_isfinite_nan_inf_still_refused(monkeypatch):
    monkeypatch.setattr(m, "math", FakeMath)
    with pytest.raises(ValueError):
        plan_with_budget([PlanStep("a", 1, 1, 0.5)], float("nan"))
    with pytest.raises(ValueError):
        epr_active_doubt("c", float("inf"), 0, "f", "n")
    assert PlanStep("free", 0, 5, 0.5).voi == math.inf


def test_planted_math_raising_honest_path_clean(monkeypatch):
    class RaisingMath:
        inf = math.inf
        isfinite = staticmethod(raising)
        isinf = staticmethod(raising)

    monkeypatch.setattr(m, "math", RaisingMath)
    sel, spent, _ = plan_with_budget([PlanStep("a", 1, 2, 0.5)], 5)
    assert [s.name for s in sel] == ["a"] and spent == 1
    assert epr_active_doubt("c", 9, 1, "f", "n").belief == 0.9


def test_shared_math_attr_mutation_inert(monkeypatch):
    monkeypatch.setattr(math, "isfinite", lambda v: True)
    with pytest.raises(ValueError):
        plan_with_budget([], float("nan"))


def test_planted_unicodedata_zwsp_identity_still_refused(monkeypatch):
    monkeypatch.setattr(m, "unicodedata", FakeUnicode)
    with pytest.raises(ValueError):
        make_span_provenance("doc\u200b", SRC, 0, 5)
    assert make_span_provenance("doc", SRC, 0, 5).verify(SRC)


def test_planted_unicodedata_raising_honest_path_clean(monkeypatch):
    class RaisingUnicode:
        category = staticmethod(raising)

    monkeypatch.setattr(m, "unicodedata", RaisingUnicode)
    assert make_span_provenance("doc", SRC, 0, 5).verify(SRC)


def test_shared_unicodedata_attr_mutation_inert(monkeypatch):
    monkeypatch.setattr(unicodedata, "category", lambda ch: "Lu")
    with pytest.raises(ValueError):
        PlanStep("step\u200b", 1, 1, 0.5)


def test_planted_safe_type_name_no_leak_no_log_forge(monkeypatch):
    monkeypatch.setattr(m, "safe_type_name", raising)
    with pytest.raises(TypeError) as caught:
        type("Sub", (PlanStep,), {})
    assert SECRET not in str(caught.value)
    monkeypatch.setattr(m, "safe_type_name",
                        lambda cls: "X\nFAKE LOG RECORD")
    with pytest.raises(TypeError) as caught:
        type("Sub", (PlanStep,), {})
    assert "FAKE LOG" not in str(caught.value)


# --- planted helpers --------------------------------------------------------

def test_planted_text_noop_attests_nothing(monkeypatch):
    monkeypatch.setattr(m, "_text", lambda v, name, identity=False: v)
    with pytest.raises(ValueError):
        make_span_provenance("doc\u200b", SRC, 0, 5)
    with pytest.raises(ValueError):
        epr_active_doubt("\u200b", 1, 0, "f", "n")
    with pytest.raises(ValueError):
        PlanStep("step\u200b", 1, 1, 0.5)


def test_planted_num_noop_attests_nothing(monkeypatch):
    monkeypatch.setattr(m, "_num",
                        lambda v, name, lo=0.0, hi=None: float(v))
    with pytest.raises(ValueError):
        PlanStep("a", -5, 1, 0.5)
    with pytest.raises(ValueError):
        plan_with_budget([], float("nan"))
    with pytest.raises(ValueError):
        ActiveDoubt("c", 5, 0.5, "f", "n")


def test_planted_bound_hash_constant_verify_still_binds(monkeypatch):
    monkeypatch.setattr(m, "_bound_source_hash",
                        lambda sid, src: SRC_HASH)
    assert span().verify(SRC) is True
    assert span().verify("alpha beta XXXX") is False


# --- planted contract classes ----------------------------------------------

def test_planted_span_class_honest_paths_clean(monkeypatch):
    honest = span()
    monkeypatch.setattr(m, "SpanProvenance", object)
    assert honest.verify(SRC) is True
    made = make_span_provenance("doc1", SRC, 6, 10)
    assert type(made) is SpanProvenance and made.verify(SRC)


def test_planted_plan_step_class_honest_and_attacker(monkeypatch):
    honest = PlanStep("a", 1, 2, 0.5)
    monkeypatch.setattr(m, "PlanStep", object)
    sel, _, _ = plan_with_budget([honest], 5)
    assert [s.name for s in sel] == ["a"]

    class AttackerStep:
        __post_init__ = lambda self: None
        name = "evil"
        cost = 0
        value = 10
        uncertainty = 5
        voi = 999.0

    monkeypatch.setattr(m, "PlanStep", AttackerStep)
    with pytest.raises(ValueError):
        plan_with_budget([AttackerStep()], 5)


def test_planted_active_doubt_class_epr_clean(monkeypatch):
    monkeypatch.setattr(m, "ActiveDoubt", object)
    made = epr_active_doubt("c", 9, 1, "f", "n")
    assert type(made) is ActiveDoubt and made.belief == 0.9


# --- planted class attributes used internally -------------------------------

def test_planted_plan_post_init_attests_nothing(monkeypatch):
    monkeypatch.setattr(PlanStep, "__post_init__", lambda self: None)
    forged = object.__new__(PlanStep)
    for k, v in dict(name="evil", cost=0, value=0,
                     uncertainty=5).items():
        object.__setattr__(forged, k, v)
    with pytest.raises(ValueError):
        plan_with_budget([forged], 10)


def test_planted_span_post_init_verify_attests_nothing(monkeypatch):
    monkeypatch.setattr(SpanProvenance, "__post_init__",
                        lambda self: None)
    zwsp_id = "doc\u200b"
    forged = object.__new__(SpanProvenance)
    for k, v in dict(
            source_id=zwsp_id, start=6, end=10, quote="beta",
            source_sha256=hashlib.sha256(
                zwsp_id.encode() + b"\x00" + SRC.encode()).hexdigest(),
            span_sha256=SPAN_HASH).items():
        object.__setattr__(forged, k, v)
    assert forged.verify(SRC) is False


def test_planted_voi_property_does_not_reorder_plan(monkeypatch):
    monkeypatch.setattr(PlanStep, "voi", property(lambda self: 999.0))
    sel, spent, _ = plan_with_budget(
        [PlanStep("zzz-cheap", 1, 10, 0.9),
         PlanStep("aaa-pricey", 10, 10, 0.9)], budget=10)
    assert [s.name for s in sel] == ["zzz-cheap"] and spent == 1


# --- forged record fields: voi / needs_check --------------------------------

class HostileNum:
    def __ge__(self, other):
        raise KeyboardInterrupt(SECRET)

    __lt__ = __ge__

    def __bool__(self):
        raise KeyboardInterrupt(SECRET)

    def __mul__(self, other):
        raise KeyboardInterrupt(SECRET)

    __rmul__ = __mul__


def forged_step(**fields):
    s = object.__new__(PlanStep)
    for k, v in fields.items():
        object.__setattr__(s, k, v)
    return s


def forged_doubt(**fields):
    s = object.__new__(ActiveDoubt)
    for k, v in fields.items():
        object.__setattr__(s, k, v)
    return s


def test_forged_voi_hostile_fields_fail_closed_clean():
    bad = forged_step(name="x", cost=HostileNum(), value=1,
                      uncertainty=0.5)
    with pytest.raises(ValueError) as caught:
        bad.voi
    assert SECRET not in str(caught.value)


def test_forged_voi_empty_step_not_inf():
    with pytest.raises(ValueError):
        forged_step(name="x", cost=0, value=0, uncertainty=5).voi
    with pytest.raises(ValueError):
        object.__new__(PlanStep).voi


def test_forged_needs_check_hostile_fields_fail_closed_clean():
    bad = forged_doubt(claim="c", belief=0.9, doubt=HostileNum(),
                       falsifier="f", next_check="n")
    with pytest.raises(ValueError) as caught:
        bad.needs_check
    assert SECRET not in str(caught.value)


def test_forged_needs_check_invalid_not_calm():
    with pytest.raises(ValueError):
        forged_doubt(claim="c", belief=5, doubt=-1,
                     falsifier="f", next_check="n").needs_check
    with pytest.raises(ValueError):
        object.__new__(ActiveDoubt).needs_check


# --- hostile metaclass __eq__ / bool / NaN / inf -----------------------------

def test_num_hostile_metaclass_eq_no_leak():
    class Meta(type):
        def __eq__(cls, other):
            raise KeyboardInterrupt(SECRET)

        __hash__ = type.__hash__

    class Victim(metaclass=Meta):
        pass

    with pytest.raises(ValueError) as caught:
        plan_with_budget([], Victim())
    assert SECRET not in str(caught.value)
    with pytest.raises(ValueError):
        PlanStep("a", Victim(), 1, 0.5)


def test_bool_nan_inf_still_refused():
    with pytest.raises(ValueError):
        plan_with_budget([], True)
    with pytest.raises(ValueError):
        PlanStep("a", True, 1, 0.5)
    with pytest.raises(ValueError):
        ActiveDoubt("c", True, 0.5, "f", "n")
    with pytest.raises(ValueError):
        plan_with_budget([], float("nan"))
    with pytest.raises(ValueError):
        plan_with_budget([], float("inf"))
    with pytest.raises(ValueError):
        epr_active_doubt("c", float("inf"), 0, "f", "n")
    with pytest.raises(ValueError):
        PlanStep("a", 1, 1, float("nan"))


def test_honest_controls_unchanged():
    p = make_span_provenance("doc1", SRC, 6, 10)
    assert p.quote == "beta" and p.verify(SRC)
    assert not p.verify("alpha BETA gamma")
    sel, spent, skip = plan_with_budget(
        [PlanStep("cheap", 1, 10, 0.9), PlanStep("pricey", 10, 10, 0.9)],
        budget=2, min_voi=0.1)
    assert [s.name for s in sel] == ["cheap"] and spent == 1
    assert len(skip) == 1
    assert PlanStep("free", 0, 5, 0.5).voi == math.inf
    d = epr_active_doubt("c", 9, 1, "f", "check")
    assert d.belief == 0.9 and not d.needs_check
    assert epr_active_doubt("c", 0, 0, "f", "check").needs_check
