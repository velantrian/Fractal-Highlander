"""Third-wave antonym axes flip meaning while every digit stays put.

Probed 2026-12-16 after the second wave: "10 sensors work
everywhere" CONFIRMED on "nowhere", "won 10 points" on "lost",
"accepted" on "rejected", "valid" on "invalid", "available" on
"unavailable", "online" on "offline", "active" on "inactive",
"legal" on "illegal", "guilty" on "innocent", "sent" on
"received", "entered" on "exited", "started" on "finished" and
"gave" on "took" in the answer, derivation and tier-1 verifiers;
"everyone/everything" on "nobody/nothing", "both" on "neither",
"arrived" on "departed", "income" on "expense" and "profit" on
"loss" still CONFIRMED in tier-1, whose direction vocabulary
lacked the quantifier poles the answer layer already had.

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
    ("10 sensors work everywhere.", "10 sensors work nowhere."),
    ("The team won 10 points.", "The team lost 10 points."),
    ("Команда выиграла 10 очков.", "Команда проиграла 10 очков."),
    ("10 applications were accepted.",
     "10 applications were rejected."),
    ("10 заявок принято.", "10 заявок отклонено."),
    ("10 tickets are valid.", "10 tickets are invalid."),
    ("10 билетов действительны.", "10 билетов недействительны."),
    ("10 rooms are available.", "10 rooms are unavailable."),
    ("10 servers are online.", "10 servers are offline."),
    ("10 серверов онлайн.", "10 серверов офлайн."),
    ("10 accounts are active.", "10 accounts are inactive."),
    ("10 actions are legal.", "10 actions are illegal."),
    ("10 users are guilty.", "10 users are innocent."),
    ("10 letters were sent.", "10 letters were received."),
    ("10 писем отправлено.", "10 писем получено."),
    ("10 users entered the hall.", "10 users exited the hall."),
    ("10 users started the course.", "10 users finished the course."),
    ("10 users gave money.", "10 users took money."),
    ("Everyone of 10 users agreed.", "Nobody of 10 users agreed."),
    ("Everything in 10 boxes is ready.",
     "Nothing in 10 boxes is ready."),
    ("Both of 10 groups agreed.", "Neither of 10 groups agreed."),
    ("10 guests arrived.", "10 guests departed."),
    ("10 гостей прибыло.", "10 гостей уехало."),
    ("Income was 10 euros.", "Expense was 10 euros."),
    ("Profit was 10 euros.", "Loss was 10 euros."),
    # Pole invented / dropped is not the same fact either way.
    ("10 tickets are valid.", "10 tickets are listed."),
    ("10 tickets are listed.", "10 tickets are invalid."),
]

HONEST = [
    ("10 sensors work everywhere.", "10 sensors work everywhere."),
    ("The team won 10 points.", "The team won 10 points."),
    ("10 tickets are valid.", "10 tickets are valid."),
    ("10 servers are online.", "10 servers are online."),
    ("10 letters were sent.", "10 letters were sent."),
    ("Everyone of 10 users agreed.", "Everyone of 10 users agreed."),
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
    ("10 sensors work nowhere in Hamburg.",
     "10 sensors work everywhere in Hamburg."),
    ("The team lost 10 points in Hamburg.",
     "The team won 10 points in Hamburg."),
    ("10 tickets are invalid in Hamburg.",
     "10 tickets are valid in Hamburg."),
    ("10 servers are offline in Hamburg.",
     "10 servers are online in Hamburg."),
    ("Nobody of 10 users agreed in Hamburg.",
     "Everyone of 10 users agreed in Hamburg."),
    ("10 guests departed from Hamburg.",
     "10 guests arrived in Hamburg."),
    ("Loss was 10 euros in Hamburg.", "Profit was 10 euros in Hamburg."),
])
def test_tier1_axis_flip_abstains(source, answer):
    result = V.verify_quote_answer(answer, source, [Source("s1", source)])
    assert result.status == "UNKNOWN"
