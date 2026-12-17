"""Space-grouped / range / dot-colon-tail numbers (probed 2026-12-16).

_has_ambiguous_number covered 1,000 / 1.000 / 1'000 / 42_000 but not
space grouping (read as head + zero operands), evidence-side ranges
(left end or both ends taken as operands), or dot/colon tails
(1.2.3 / 10:30 / 1:2 read as their head) -- each false-confirmed.
Exact dates stay anchors, not ranges.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation as verify


@pytest.mark.parametrize("claim,evidence", [
    ("Alpha total is 1 euros",
     "Alpha budget is 1 000 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 1 euros",
     "Alpha budget is 1\u00a0000 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 1 euros",
     "Alpha budget is 1\u2009000 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 1 euros",
     "Alpha budget is 1٬000 euros\nAlpha reserve is 0 euros"),
    ("Alpha budget is 10 euros", "Alpha budget is 10-12 euros"),
    ("Alpha total is 10 euros",
     "Alpha budget is 10-12 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 22 euros",
     "Alpha budget is 10–12 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 22 euros",
     "Alpha budget is 10 to 12 euros\nAlpha reserve is 0 euros"),
    ("Alpha version is 1.2", "Alpha version is 1.2.3"),
    ("Alpha meeting is 10", "Alpha meeting is 10:30"),
    ("Alpha ratio is 1", "Alpha ratio is 1:2"),
])
def test_nonplain_forms_abstain(claim, evidence):
    assert verify(claim, evidence).status is not AnswerStatus.CONFIRMED


def test_honest_arithmetic_still_confirms():
    result = verify(
        "Alpha total is 1000 euros",
        "Alpha budget is 600 euros\nAlpha reserve is 400 euros")
    assert result.status is AnswerStatus.CONFIRMED


def test_iso_date_duration_still_confirms():
    result = verify(
        "Alpha duration between 2026-01-01 and 2026-01-11 is 10 days",
        "Alpha starts 2026-01-01\nAlpha ends 2026-01-11")
    assert result.status is AnswerStatus.CONFIRMED
    assert result.method == "date_duration"
