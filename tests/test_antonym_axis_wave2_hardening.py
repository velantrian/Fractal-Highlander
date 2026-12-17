"""Second-wave antonym axes flip meaning while every digit stays put.

Probed 2026-12-16 after the direction wave: "100 users joined before
noon" CONFIRMED on "after noon", "10 users are allowed" on
"forbidden", "required" on "optional", "included" on "excluded",
"passed" on "failed", "present" on "absent" and "early" on "late"
in both the answer and derivation verifiers (tier-1 had before/after
as comparators, the other axes nowhere). The derivation paraphrase
path also dropped phrase bounds: a bare "100 users joined" CONFIRMED
on "at most 100 users joined" because its qualifier signature only
knew single bound words, never the at-least/at-most/up-to phrases
the literal verifier already treats as min/max/up_to labels.

Each pole is a qualifier/direction label (allowed shares the may
pole, required the must pole, so honest synonyms still confirm);
a flip, an invented pole or a dropped pole abstains.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

# (answer, evidence)
FLIPS = [
    ("100 users joined before noon.", "100 users joined after noon."),
    ("100 users joined after noon.", "100 users joined before noon."),
    ("Встреча начнётся после 10 часов.", "Встреча начнётся до 10 часов."),
    ("10 users are allowed.", "10 users are forbidden."),
    ("10 users are forbidden.", "10 users are allowed."),
    ("10 users are required.", "10 users are optional."),
    ("10 items are included.", "10 items are excluded."),
    ("The test passed with 100 points.",
     "The test failed with 100 points."),
    ("Тест сдан на 100 баллов.", "Тест провален на 100 баллов."),
    ("10 users are present.", "10 users are absent."),
    ("10 users arrived early.", "10 users arrived late."),
    ("10 пользователей пришло рано.", "10 пользователей пришло поздно."),
    ("Файл добавлен в 10 папок.", "Файл удалён из 10 папок."),
    ("10 users are alive.", "10 users are dead."),
    # Pole invented / dropped is not the same fact either way.
    ("10 users are allowed.", "10 users are listed."),
    ("10 users are listed.", "10 users are forbidden."),
]

HONEST = [
    ("100 users joined before noon.", "100 users joined before noon."),
    ("10 users are allowed.", "10 users are allowed."),
    ("10 users may enter.", "10 users are allowed to enter."),
    ("10 users must register.", "10 users are required to register."),
    ("10 items are included.", "10 items are included."),
    ("The test passed with 100 points.",
     "The test passed with 100 points."),
    ("10 users arrived early.", "10 users arrived early."),
]

# Phrase bounds dropped/invented in the derivation paraphrase path.
BOUND_DROPS = [
    ("100 users joined.", "At most 100 users joined."),
    ("100 users joined.", "At least 100 users joined."),
    ("100 users joined.", "Up to 100 users joined."),
    ("100 пользователей пришло.", "Не более 100 пользователей пришло."),
    ("100 пользователей пришло.", "Не менее 100 пользователей пришло."),
    ("At most 100 users joined.", "100 users joined."),
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_axis_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_axis_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_axis_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_axis_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", BOUND_DROPS)
def test_derivation_phrase_bound_not_dropped(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("source,answer", [
    ("10 users are allowed in Hamburg today.",
     "10 users are forbidden in Hamburg today."),
    ("10 items are included in the Hamburg list.",
     "10 items are excluded in the Hamburg list."),
    ("The test passed with 100 points in Hamburg.",
     "The test failed with 100 points in Hamburg."),
    ("10 users are present in Hamburg today.",
     "10 users are absent in Hamburg today."),
])
def test_tier1_axis_flip_abstains(source, answer):
    result = V.verify_quote_answer(answer, source, [Source("s1", source)])
    assert result.status == "UNKNOWN"
