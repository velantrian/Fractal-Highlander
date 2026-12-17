"""Seventh-wave numeric forms: ordinals, dozen/quarter, sign words,
grouped thousands, ranges and roman chapters.

Probed 2026-12-16: "the 1st of 10" confirmed "the 2nd of 10" in
all three layers (extraction dropped the ordinal, only bare 10 was
checked); tier-1 confirmed "a dozen" on both 10 and 12, "minus 10"
on bare 10, "1,000" on 1 (comma canonicalised to a decimal dot),
"1-й" on "2-й" and "Chapter X" on "Chapter V"; derivation and
tier-1 confirmed the range "10-12" on a bare "10" (no number was
emitted for the range at all).  Answer/derivation also confirmed
"a dozen people and 5 dogs" on "10 people and 5 dogs" beside a
true neighbouring claim.

Each form is now an exact claim/label in every layer; a flip, an
invented form or a dropped one abstains, honest same-form claims
still confirm.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

# (answer, evidence) -- must abstain in every layer
FLIPS = [
    ("The 1st of 10 people attended in Hamburg.",
     "The 2nd of 10 people attended in Hamburg."),
    ("The 3rd of 10 people attended in Hamburg.",
     "The 4th of 10 people attended in Hamburg."),
    ("1-й из 10 человек пришёл в Гамбурге.",
     "2-й из 10 человек пришёл в Гамбурге."),
    ("A dozen people and 5 dogs in Hamburg.",
     "10 people and 5 dogs in Hamburg."),
    ("Дюжина человек и 5 собак в Гамбурге.",
     "10 человек и 5 собак в Гамбурге."),
    ("A quarter of 10 people and 5 dogs in Hamburg.",
     "Half of 10 people and 5 dogs in Hamburg."),
    ("Четверть из 10 человек и 5 собак в Гамбурге.",
     "Половина из 10 человек и 5 собак в Гамбурге."),
    ("Minus 10 degrees and 5 people in Hamburg.",
     "10 degrees and 5 people in Hamburg."),
    ("Минус 10 градусов и 5 человек в Гамбурге.",
     "10 градусов и 5 человек в Гамбурге."),
    ("Plus 10 degrees and 5 people in Hamburg.",
     "Minus 10 degrees and 5 people in Hamburg."),
    ("1,000 people and 5 dogs in Hamburg.",
     "1 people and 5 dogs in Hamburg."),
    ("1.000 people and 5 dogs in Hamburg.",
     "1 people and 5 dogs in Hamburg."),
    ("10-12 people attended in Hamburg.",
     "10 people attended in Hamburg."),
    ("10-12 people attended in Hamburg.",
     "12 people attended in Hamburg."),
    ("Chapter X lists 10 people in Hamburg.",
     "Chapter V lists 10 people in Hamburg."),
]

HONEST = [
    ("The 1st of 10 people attended in Hamburg.",
     "The 1st of 10 people attended in Hamburg."),
    ("1-й из 10 человек пришёл в Гамбурге.",
     "1-й из 10 человек пришёл в Гамбурге."),
    ("A dozen people and 5 dogs in Hamburg.",
     "A dozen people and 5 dogs in Hamburg."),
    ("Minus 10 degrees and 5 people in Hamburg.",
     "Minus 10 degrees and 5 people in Hamburg."),
    ("10-12 people attended in Hamburg.",
     "10-12 people attended in Hamburg."),
    ("Chapter X lists 10 people in Hamburg.",
     "Chapter X lists 10 people in Hamburg."),
    ("10 people attended in Hamburg.",
     "10 people attended in Hamburg."),
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave7_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave7_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave7_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave7_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave7_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave7_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
