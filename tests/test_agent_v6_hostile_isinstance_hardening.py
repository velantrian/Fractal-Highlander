"""Hostile __class__ must not reach agent_v6 calc isinstance sites.

Raw isinstance consulted the object's __class__: a raising property
escaped as KeyboardInterrupt past ``except Exception``, and a spoofed
__class__ = ast.Name was accepted as a bound operand (probe
2026-12-17, HOLES=4/5 before the fix). _isinstance_safe checks the
real type; honest AST/Decimal/bool values are unchanged. Calc cap
refusals carry a structured reason_code for audit.
"""
import ast
from decimal import Decimal

import pytest

from core.agent_v6 import HostToolbox, _isinstance_safe


def _hostile():
    class Hostile:
        @property
        def __class__(self):
            raise KeyboardInterrupt("probe-secret")

    return Hostile()


def _spoof_name():
    class Spoof:
        __class__ = ast.Name
        id = "a"

    return Spoof()


def test_safe_guard_rejects_hostile_and_spoof():
    assert _isinstance_safe(_hostile(), ast.Name) is False
    assert _isinstance_safe(_spoof_name(), ast.Name) is False
    assert _isinstance_safe(_spoof_name(), str) is False


def test_safe_guard_honest_values_unchanged():
    assert _isinstance_safe(ast.Name(id="a", ctx=ast.Load()), ast.Name)
    assert _isinstance_safe(True, bool)
    assert _isinstance_safe(Decimal("1.5"), Decimal)
    assert not _isinstance_safe(Decimal("1.5"), bool)
    assert not _isinstance_safe(1, bool)


def test_validate_expr_hostile_and_spoof_unsupported():
    for bad in (_hostile(), _spoof_name()):
        out = HostToolbox._validate_expr(bad, {"a"})
        assert isinstance(out, str) and "unsupported" in out
        assert "probe-secret" not in out


def test_eval_hostile_and_spoof_raise_clean_value_error():
    tb = HostToolbox.__new__(HostToolbox)
    for bad in (_hostile(), _spoof_name()):
        with pytest.raises(ValueError, match="unsupported expression"):
            tb._eval(bad, {"a": Decimal(7)})


def test_validate_expr_honest_and_cap_reason_code():
    assert HostToolbox._validate_expr(
        ast.parse("a + b", mode="eval"), {"a", "b"}) is None
    big = ast.parse(" + ".join(["a"] * 600), mode="eval")
    out = HostToolbox._validate_expr(big, {"a"})
    assert out.startswith("reason_code=expr_cap_exceeded:")
