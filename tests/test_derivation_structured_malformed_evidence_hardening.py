"""Malformed/duplicate structured evidence must abstain, not drop.

A row that looks like structured evidence but fails strict parsing
(extra element, float, truncated JSON, wrong arity) used to be
silently skipped by every structured solver, so a claim recomputed
from the surviving rows was confirmed while the dropped row — a
cheaper arc, an extra operation, another UTC period — contradicted
it.  A second header (begins-at / variables / Compare) was likewise
ignored in favour of the first.
"""
import pytest

from core.derivation_verifier import verify_with_derivation as verify
from tests.test_derivation_structured_label_assertion_hardening import CASES

EXTRAS = {
    "pipeline": [
        '  - ["add", "1000", "extra"]',
        '  - ["add", 1000]',
        '  - ["add", 1000.0]',
        '  - ["add", "1000"',
        '  - {"add": "1000"}',
        "An exact scalar settlement begins at 9999 credits.",
    ],
    "route": [
        '  - ["A", "B", 1.0, 1]',
        '  - ["A", "B", 1, 1, "x"]',
        '  - ["A", "B", 1]',
        '  - ["A", "B", 1, 1',
        '  - ["A", "B", "1", 1]',
    ],
    "offset": [
        '  - ["2025-01-01T00:00Z", "2025-01-02T00:00Z", 0, "x"]',
        '  - ["2025-01-01T00:00Z",',
        "Compare L2 (first) and L1 (second).",
        "  - L3: not-a-time",
    ],
    "boolean": [
        'Boolean variables ["A", "B", "C"]',
        "- S2 A AND NOT B",
        "- T1: NOT A",
    ],
}


@pytest.mark.parametrize("solver", sorted(CASES))
def test_legitimate_evidence_still_confirms(solver):
    evidence, claim, _label = CASES[solver]
    assert verify(claim, evidence).confirmed


@pytest.mark.parametrize(
    "solver,extra",
    [(solver, extra) for solver in sorted(EXTRAS)
     for extra in EXTRAS[solver]])
def test_malformed_or_duplicate_evidence_does_not_confirm(solver, extra):
    evidence, claim, _label = CASES[solver]
    assert not verify(claim, evidence + "\n" + extra).confirmed
