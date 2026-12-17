"""Structured claim labels are an allowlist, not free assertion text.

A bold "label" line used to pass the remainder check unchecked, so a
substantive assertion without digits (or with a number spelled out)
rode along on a correct structured JSON claim and was confirmed.
Only the solver's own labels may accompany its JSON values.
"""
import pytest

from core.derivation_verifier import verify_with_derivation as verify

CASES = {
    "pipeline": (
        "An exact scalar settlement begins at 100/1 credits.\n"
        '  - ["add", "10"]\n'
        '  - ["round", "7"]',
        '- **Intermediate values:** `["110", "112"]`\n'
        '- **Policy comparison:** `{"actual_final": "112", '
        '"actual_minus_delayed": "0", '
        '"actual_relative_change_percent": "12", '
        '"delayed_round_final": "112"}`',
        "Intermediate values",
    ),
    "route": (
        'Directed network with vertices ["A", "B"]. Source A, target B, '
        "require checkpoints [] in any order, resource sum at most 10, "
        "and no additional forbidden vertex.\n"
        '  - ["A", "B", 5, 1]',
        '- **Unconstrained optimum:** `{"cost": 5, "paths": ["A>B"]}`\n'
        '- **Constrained optimum:** `{"cost": 5, "paths": ["A>B"]}`',
        "Unconstrained optimum",
    ),
    "boolean": (
        'Boolean variables ["A", "B"]\n'
        "- S1: A AND B",
        '- **Consistency:** `{"consistent": true, '
        '"minimal_inconsistent_subsets": []}`\n'
        '- **Repairs:** `{"all_minimum_repairs": [[]], '
        '"minimum_removed": 0}`',
        "Consistency",
    ),
    "offset": (
        "A fictional timezone uses exactly these UTC periods "
        "(start inclusive, end exclusive, offset in minutes; "
        "local = UTC + offset).\n"
        '  - ["2025-01-01T00:00Z", "2025-01-02T00:00Z", 60]\n'
        "  - L1: 2025-01-01T02:00\n"
        "  - L2: 2025-01-01T03:00\n"
        "Compare L1 (first) and L2 (second).",
        '- **UTC candidates:** `{"L1": ["2025-01-01T01:00Z"], '
        '"L2": ["2025-01-01T02:00Z"]}`\n'
        '- **Elapsed possibilities:** `{"order": "first strictly earlier", '
        '"signed_minutes": [60]}`',
        "UTC candidates",
    ),
}

ASSERTIONS = [
    "Alpha is guilty and owes everything to Beta",
    "Alpha owes Beta one hundred credits",
    "Alpha did not pay Beta and never will",
    "Альфа виновна и должна всё Бете",
]


@pytest.mark.parametrize("solver", sorted(CASES))
def test_legitimate_labels_still_confirm(solver):
    evidence, claim, _label = CASES[solver]
    assert verify(claim, evidence).confirmed


@pytest.mark.parametrize("solver", sorted(CASES))
@pytest.mark.parametrize("assertion", ASSERTIONS)
def test_assertion_as_label_does_not_confirm(solver, assertion):
    evidence, claim, label = CASES[solver]
    forged = claim.replace(f"**{label}:**", f"**{assertion}:**", 1)
    assert forged != claim
    assert not verify(forged, evidence).confirmed


@pytest.mark.parametrize("solver", sorted(CASES))
def test_extra_label_only_assertion_line_does_not_confirm(solver):
    evidence, claim, _label = CASES[solver]
    extra = "**Beta has already paid in full:**"
    assert not verify(extra + "\n" + claim, evidence).confirmed
    assert not verify(claim + "\n" + extra, evidence).confirmed
    assert not verify(claim + "\n- " + extra, evidence).confirmed


@pytest.mark.parametrize("solver", sorted(CASES))
def test_duplicate_legitimate_label_line_does_not_confirm(solver):
    # The claim is exactly its labelled JSON values: a second copy of
    # a legitimate label with no value of its own is extra text.
    evidence, claim, label = CASES[solver]
    extra = f"**{label}:**"
    assert not verify(extra + "\n" + claim, evidence).confirmed
    assert not verify(claim + "\n" + extra, evidence).confirmed
