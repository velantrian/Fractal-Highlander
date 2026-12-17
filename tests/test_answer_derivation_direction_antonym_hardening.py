"""Direction/antonym axes flip meaning while every digit stays put.

Tier-1 verifier closed this 2026-12-16, but answer/derivation lagged:
"price fell to 100" CONFIRMED on "price rose to 100", "10 shops are
open" on "closed", "tomorrow" on "yesterday", "must pay 10" on "may",
"все 10" on "некоторые 10", and "5 percent" on "5 percentage points".
Each axis pole is a qualifier label: a flip, an invented direction or
a dropped direction abstains; synonyms share a pole, so honest
rewording still confirms.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation

FLIPS = [
    ("The price fell to 100 euros.", "The price rose to 100 euros."),
    ("Revenue grew by 25 percent.", "Revenue fell by 25 percent."),
    ("10 shops are open.", "10 shops are closed."),
    ("Tomorrow 10 users arrive.", "Yesterday 10 users arrive."),
    ("10 people are inside.", "10 people are outside."),
    ("He must pay 10 euros.", "He may pay 10 euros."),
    ("The station is 5 km north.", "The station is 5 km south."),
    ("He bought 10 shares.", "He sold 10 shares."),
    ("Цена упала до 100 евро.", "Цена выросла до 100 евро."),
    ("Все 10 пользователей согласны.", "Некоторые 10 пользователей согласны."),
    ("The rate is 5 percent.", "The rate is 5 percentage points."),
    ("The rate is 5 percentage points.", "The rate is 5 percent."),
    ("Ставка выросла на 5 процентов.",
     "Ставка выросла на 5 процентных пунктов."),
    # Direction invented / dropped is not the same fact either way.
    ("The price fell to 100 euros.", "The price is 100 euros."),
    ("The price is 100 euros.", "The price rose to 100 euros."),
]

HONEST = [
    ("The price rose to 100 euros.", "The price rose to 100 euros."),
    ("The price increased to 100 euros.", "The price rose to 100 euros."),
    ("10 shops are open.", "10 shops are open."),
    ("Все 10 пользователей согласны.", "Все 10 пользователей согласны."),
    ("The rate is 5 percent.", "The rate is 5 percent."),
    ("The rate is 5 percentage points.",
     "The rate is 5 percentage points."),
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_direction_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_direction_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_direction_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_direction_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED
