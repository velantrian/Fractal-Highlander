"""Sign / percent / slash glyph twins (probed 2026-12-16).

The plain parser read only the ASCII digits and dropped the glyph
around them: a fullwidth/small/en-dash minus before 5 confirmed a
total of +5, a per-mille/fullwidth-percent tail confirmed a bare 5
(and a bare 5 confirmed a per-mille claim), and a fraction-slash
1⁄2 confirmed both 1 and 2.  Like fullwidth digits, these glyphs
state a distinct quantity: never fold them into ASCII, abstain --
while the identical glyph on both sides still confirms literally.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation as verify


@pytest.mark.parametrize("claim,evidence", [
    # Minus twins before the operand: -5 is not +5.
    ("Alpha total is 5 euros",
     "Alpha budget is \uff0d5 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \ufe635 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20135 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20105 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20115 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20125 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20145 euros\nAlpha reserve is 0 euros"),
    ("Alpha total is 5 euros",
     "Alpha budget is \u20435 euros\nAlpha reserve is 0 euros"),
    # Percent-like tails are a unit, not decoration.
    ("Alpha rate is 5", "Alpha rate is 5\u2030 today"),
    ("Alpha rate is 5", "Alpha rate is 5\u2031 today"),
    ("Alpha rate is 5", "Alpha rate is 5\uff05 today"),
    ("Alpha rate is 5", "Alpha rate is 5\ufe6a today"),
    ("Alpha rate is 5", "Alpha rate is 5\u066a today"),
    ("Alpha rate is 5\u2030", "Alpha rate is 5 today"),
    ("Alpha rate is 5%", "Alpha rate is 5\uff05 today"),
    # Slash twins between digits are a fraction, not either end.
    ("Alpha share is 1", "Alpha share is 1\u20442 of total"),
    ("Alpha share is 2", "Alpha share is 1\u20442 of total"),
    ("Alpha share is 1", "Alpha share is 1\uff0f2 of total"),
    ("Alpha share is 1", "Alpha share is 1\u22152 of total"),
    ("Alpha share is 1", "Alpha share is 1\ufe682 of total"),
    ("Alpha share is 0.5", "Alpha share is 1\u20442 of total"),
])
def test_glyph_twins_abstain(claim, evidence):
    assert verify(claim, evidence).status is not AnswerStatus.CONFIRMED


def test_identical_per_mille_still_confirms():
    result = verify("Alpha rate is 5\u2030",
                    "Alpha rate is 5\u2030 today")
    assert result.status is AnswerStatus.CONFIRMED


def test_identical_fraction_slash_still_confirms():
    result = verify("Alpha share is 1\u20442",
                    "Alpha share is 1\u20442 of total")
    assert result.status is AnswerStatus.CONFIRMED


def test_honest_arithmetic_still_confirms():
    result = verify(
        "Alpha total is 5 euros",
        "Alpha budget is \u22125 euros\nAlpha reserve is 10 euros")
    assert result.status is AnswerStatus.CONFIRMED


def test_honest_percent_still_confirms():
    result = verify("Alpha rate is 5%", "Alpha rate is 5% today")
    assert result.status is AnswerStatus.CONFIRMED
