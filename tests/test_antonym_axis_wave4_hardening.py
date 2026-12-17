"""Fourth-wave antonym axes flip meaning while every digit stays put.

Probed 2026-12-16 after the third wave: "10 items are public"
CONFIRMED on "private", "visible" on "hidden", "safe" on
"dangerous", "hired" on "fired", "imports" on "exports",
"maximum" on "minimum", "locked" on "unlocked" and two dozen
more state/role axes in the answer, derivation and tier-1
verifiers. always/never, true/false and approved/denied already
abstained through the negation layer and are not duplicated.

Each pole is a qualifier/direction label in both vocabularies
(derivation shares the answer one); a flip, an invented pole or
a dropped pole abstains, synonyms share a pole.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

# (answer, evidence)
FLIPS = [
    ("10 items are public.", "10 items are private."),
    ("10 items are visible.", "10 items are hidden."),
    ("10 items are visible.", "10 items are invisible."),
    ("10 files are known.", "10 files are unknown."),
    ("10 routes are safe.", "10 routes are dangerous."),
    ("10 answers are correct.", "10 answers are wrong."),
    ("10 moves are possible.", "10 moves are impossible."),
    ("10 permits are permanent.", "10 permits are temporary."),
    ("10 servers are local.", "10 servers are remote."),
    ("10 goods are domestic.", "10 goods are foreign."),
    ("10 reports are internal.", "10 reports are external."),
    ("10 rooms are upper.", "10 rooms are lower."),
    ("Imports were 10 tons.", "Exports were 10 tons."),
    ("10 workers were hired.", "10 workers were fired."),
    ("10 workers were promoted.", "10 workers were demoted."),
    ("10 plans were supported.", "10 plans were opposed."),
    ("10 results are positive.", "10 results are negative."),
    ("10 bills are paid.", "10 bills are unpaid."),
    ("10 papers are published.", "10 papers are unpublished."),
    ("10 forms are signed.", "10 forms are unsigned."),
    ("10 tasks are complete.", "10 tasks are incomplete."),
    ("10 boxes are full.", "10 boxes are empty."),
    ("10 guards are asleep.", "10 guards are awake."),
    ("10 workers are employed.", "10 workers are unemployed."),
    ("10 trains leave in the morning.", "10 trains leave in the evening."),
    ("10 festivals are in summer.", "10 festivals are in winter."),
    ("The maximum is 10 euros.", "The minimum is 10 euros."),
    ("10 users borrowed money.", "10 users lent money."),
    ("10 users deposited money.", "10 users withdrew money."),
    ("10 doors are locked.", "10 doors are unlocked."),
    ("10 devices are connected.", "10 devices are disconnected."),
    ("10 features are enabled.", "10 features are disabled."),
    ("10 файлов видимы.", "10 файлов скрыты."),
    ("10 маршрутов безопасны.", "10 маршрутов опасны."),
    ("10 разрешений постоянны.", "10 разрешений временны."),
    ("Импорт составил 10 тонн.", "Экспорт составил 10 тонн."),
    ("10 работников наняты.", "10 работников уволены."),
    ("10 счетов оплачены.", "10 счетов неоплачены."),
    ("10 дверей заблокированы.", "10 дверей разблокированы."),
    # Pole invented / dropped is not the same fact either way.
    ("10 items are public.", "10 items are listed."),
    ("10 items are listed.", "10 items are private."),
]

HONEST = [
    ("10 items are public.", "10 items are public."),
    ("10 items are visible.", "10 items are visible."),
    ("10 workers were hired.", "10 workers were hired."),
    ("The maximum is 10 euros.", "The maximum is 10 euros."),
    ("10 doors are locked.", "10 doors are locked."),
    ("10 файлов видимы.", "10 файлов видимы."),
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


@pytest.mark.parametrize("source,answer", [
    ("10 items are private in Hamburg.", "10 items are public in Hamburg."),
    ("10 items are hidden in Hamburg.", "10 items are visible in Hamburg."),
    ("10 workers were fired in Hamburg.", "10 workers were hired in Hamburg."),
    ("Exports were 10 tons in Hamburg.", "Imports were 10 tons in Hamburg."),
    ("The minimum is 10 euros in Hamburg.",
     "The maximum is 10 euros in Hamburg."),
    ("10 doors are unlocked in Hamburg.", "10 doors are locked in Hamburg."),
    ("10 features are disabled in Hamburg.",
     "10 features are enabled in Hamburg."),
])
def test_tier1_axis_flip_abstains(source, answer):
    result = V.verify_quote_answer(answer, source, [Source("s1", source)])
    assert result.status == "UNKNOWN"
