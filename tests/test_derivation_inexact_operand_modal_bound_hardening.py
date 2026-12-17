"""Derivation verifier: bound/modal operands are not exact operands.

Red (2026-12-16): _operand_blocking stripped every dir:/quant: label,
so a maximum/minimum/may/must/forbidden/optional/possible/tomorrow/
some/half/double/unknown operand recomputed as an exact part and
confirmed the total (Russian максимум already abstained, English
maximum did not).  The paraphrase signature also lacked cannot/
contractions, might/could/should and the literal layer's bound words
(within/exceeds/fewer), and German umlaut qualifiers (höchstens,
über, ungefähr) split past the tokeniser; mindestens/höchstens/capped
confirmed a plain quantity through the literal trace.
"""

import pytest

from core.derivation_verifier import verify_with_derivation as verify

RESERVE = "\nAlpha reserve is 40 euros"


@pytest.mark.parametrize("operand_line", [
    "Alpha budget is maximum 40 euros",
    "Alpha budget is minimum 40 euros",
    "Alpha budget is максимум 40 euros",
    "Alpha may receive budget 40 euros",
    "Alpha must receive budget 40 euros",
    "Alpha budget is forbidden 40 euros",
    "Alpha budget is optional 40 euros",
    "Alpha budget is possible 40 euros",
    "Alpha tomorrow budget is 40 euros",
    "Some Alpha budget is 40 euros",
    "Alpha budget is double 40 euros",
    "Alpha budget is half 40 euros",
    "Alpha budget is unknown 40 euros",
    "Alpha budget is mindestens 40 euros",
    "Alpha budget is höchstens 40 euros",
    "Alpha budget is capped at 40 euros",
    "Alpha budget is within 40 euros",
    "Alpha budget exceeds 40 euros",
    "Alpha budget is fewer than 40 euros",
])
def test_inexact_operand_does_not_recompute_total(operand_line):
    result = verify("Alpha total is 80 euros", operand_line + RESERVE)
    assert not result.confirmed


@pytest.mark.parametrize("evidence", [
    "Alpha cannot be the owner",
    "Alpha isn't the owner",
    "Alpha might be the owner",
    "Alpha could be the owner",
    "Alpha should be the owner",
])
def test_plain_claim_not_confirmed_by_negated_or_modal_evidence(evidence):
    assert not verify("Alpha is the owner", evidence).confirmed


@pytest.mark.parametrize("evidence", [
    "Alpha budget is maximum 40 euros",
    "Alpha budget is mindestens 40 euros",
    "Alpha budget is höchstens 40 euros",
    "Alpha budget is capped at 40 euros",
    "Alpha budget is within 40 euros",
    "Alpha budget exceeds 40 euros",
    "Alpha budget is fewer than 40 euros",
    "Alpha budget is über 40 euros",
    "Alpha budget is ungefähr 40 euros",
    "Alpha cannot receive budget 40 euros",
])
def test_plain_quantity_not_confirmed_by_bound_evidence(evidence):
    assert not verify("Alpha budget is 40 euros", evidence).confirmed


def test_bound_claim_not_confirmed_by_plain_evidence():
    assert not verify(
        "Alpha budget is maximum 40 euros",
        "Alpha budget is 40 euros").confirmed


@pytest.mark.parametrize("evidence", [
    "Alpha start maximum 2027-01-01\nAlpha end 2027-01-11",
    "Alpha may start 2027-01-01\nAlpha end 2027-01-11",
])
def test_inexact_date_does_not_anchor_duration(evidence):
    assert not verify(
        "Alpha duration between dates is 10 days", evidence).confirmed


def test_exact_operands_and_movement_pole_still_confirm():
    assert verify(
        "Alpha total is 80 euros",
        "Alpha budget is 40 euros" + RESERVE).confirmed
    # A movement pole still states the exact operand.
    assert verify(
        "Alpha total is 80 euros",
        "Alpha price rose to 40 euros" + RESERVE).confirmed


def test_same_qualifier_on_both_sides_still_confirms():
    assert verify(
        "Alpha budget is maximum 40 euros",
        "Alpha budget is maximum 40 euros").confirmed
    assert verify(
        "Alpha budget is mindestens 40 euros",
        "Alpha budget is mindestens 40 euros").confirmed
    assert verify(
        "Alpha might be the owner", "Alpha might be the owner").confirmed
    assert verify(
        "Alpha cannot be the owner",
        "Alpha cannot be the owner").confirmed
    assert verify(
        "Alpha budget is 40 euros", "Alpha budget is 40 euros").confirmed


def test_exact_dates_still_confirm_duration():
    assert verify(
        "Alpha duration between dates is 10 days",
        "Alpha start 2027-01-01\nAlpha end 2027-01-11").confirmed
