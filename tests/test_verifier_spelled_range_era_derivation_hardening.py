"""Spelled/range/era/derivation hardening (2026-12-16 autonomous cycle).

Answer verifier: spelled-out cardinals EN/RU extracted no claim and
rode on a neighbouring true number; word ranges ("from 450 to 500")
confirmed a plain endpoint and their flip; era markers in evidence
("450 BC") were dropped; e-notation extracted no claim; sq/cu units
and Mbps-vs-MBps (bits vs bytes) folded away; evidence-only currency
and am/pm were ignored.

Derivation verifier: nonplain numeric forms were truncated to an
ASCII prefix (42e1/42k/0x2A/1'000), 1/0 was dropped, symbolic bounds
recomputed as exact, a mean confirmed from a subset, a duplicated
line double-counted, a year/incidental unit became an operand,
"per cent" missed the percent flag, hypothetical/example/question
operands recomputed as facts, and a "total" claim literal-confirmed
on a part line.

Observer/memory_ops: Cn invisible twin ids, U+FFA0 accept-then-crash,
chat-marker separator/homoglyph respellings, and newline forgery of
rendered context/evidence lines.
"""

import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.memory_ops import _canon_marker, _one_line
from core.observer import EssenceState, IndexEntry

BAD_ANSWER = [
    ("Total is 450 answers.", "Total is from 450 to 500 answers."),
    ("Total is 500 answers.", "Total is 450 through 500 answers."),
    ("Total is from 500 to 450 answers.",
     "Total is from 450 to 500 answers."),
    ("Temp is 5 degrees.", "Temp is -5 to 5 degrees."),
    ("Event in 450.", "Event in 450 BC."),
    ("Событие в 450 году.", "Событие в 450 году до н.э."),
    ("Total is 2e9 answers and code 777.",
     "Total is 3e9 answers and code 777."),
    ("Area is 450 sq m.", "Area is 450 m."),
    ("Area is 450 m.", "Area is 450 sq m."),
    ("Volume is 450 cu m.", "Volume is 450 m."),
    ("Speed is 450 Mbps.", "Speed is 450 MBps."),
    ("Price is 450.", "Price is $450."),
    ("Start at 12:30.", "Start at 12:30 pm."),
    ("There are four hundred fifty answers and code 777.",
     "There are five hundred answers and code 777."),
    ("Всего четыреста пятьдесят ответов и код 777.",
     "Всего пятьсот ответов и код 777."),
    ("Share is twelve percent and code 777.",
     "Share is twenty percent and code 777."),
    ("Доля двенадцать процентов и код 777.",
     "Доля двадцать процентов и код 777."),
    ("Total is forty-five answers and code 777.",
     "Total is fifty answers and code 777."),
    ("Total is ten answers and code 777.",
     "Total is twenty answers and code 777."),
]

GOOD_ANSWER = [
    "Total is from 450 to 500 answers.",
    "Event in 450 BC.",
    "Total is 2e9 answers.",
    "Area is 450 sq m.",
    "Speed is 450 Mbps.",
    "Price is $450.",
    "Start at 12:30 pm.",
    "One of the answers, code 777.",
]


@pytest.mark.parametrize("answer,evidence", BAD_ANSWER)
def test_answer_false_confirmations_abstain(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("text", GOOD_ANSWER)
def test_answer_same_text_still_confirms(text):
    status, _, _ = verify_against_evidence(text, text)
    assert status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", [
    ("There are four hundred fifty answers.", "There are 450 answers."),
    ("Всего четыреста пятьдесят ответов.", "Всего 450 ответов."),
    ("Share is 12%.", "Share is twelve percent."),
])
def test_spelled_and_digit_forms_agree(answer, evidence):
    status, _, _ = verify_against_evidence(answer, evidence)
    assert status is AnswerStatus.CONFIRMED


EVIDENCE = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
BAD_DERIVATION = [
    ("The Alpha total is 42e1 euros.", EVIDENCE),
    ("The Alpha total is 42_000 euros.", EVIDENCE),
    ("The Alpha total is 42 thousand euros.", EVIDENCE),
    ("The Alpha total is 42k euros.", EVIDENCE),
    ("The Alpha total is 0x2A euros.",
     "Alpha budget is 0 euros.\nAlpha reserve is 0 euros."),
    ("The Alpha total is 3 euros.",
     "Alpha budget is 1e3 euros.\nAlpha reserve is 2 euros."),
    ("The Alpha total is 2 euros.",
     "Alpha budget is 1/0 euros.\nAlpha reserve is 2 euros."),
    ("The Alpha total is 2 euros.", EVIDENCE),
    ("The Alpha total is >42 euros.", EVIDENCE),
    ("The Alpha total is ≠42 euros.", EVIDENCE),
    ("The Alpha total is 42+ euros.", EVIDENCE),
    ("The Alpha total is 42 euros.",
     "Alpha budget is ≥40 euros.\nAlpha reserve is 2 euros."),
    ("The Alpha total is 42 euros.",
     "Alpha budget is ~40 euros.\nAlpha reserve is 2 euros."),
    ("The Alpha mean is 15 euros.",
     "Alpha score is 10 euros.\nAlpha score is 20 euros.\n"
     "Alpha score is 60 euros."),
    ("The Alpha total is 80 euros.",
     "Alpha budget is 40 euros.\nAlpha budget is 40 euros."),
    ("The Alpha total is 2066 euros.",
     "Alpha in 2026 has a budget of 40 euros."),
    ("The Alpha total is 20 miles.",
     "Alpha length is 10 km, shown on a miles chart.\n"
     "Alpha width is 10 km, shown on a miles chart."),
    ("The Alpha total is 250 euros.",
     "Alpha discount is 50 per cent of the euros price.\n"
     "Alpha price is 200 euros."),
    ("The Alpha total is 42 euros.",
     "If Alpha budget were 40 euros, it would help.\n"
     "Alpha reserve is 2 euros."),
    ("The Alpha total is 42 euros.",
     "Example only: Alpha budget is 40 euros.\n"
     "Alpha reserve is 2 euros."),
    ("The Alpha total is 42 euros.",
     "Is Alpha budget 40 euros?\nAlpha reserve is 2 euros."),
]


@pytest.mark.parametrize("claim,evidence", BAD_DERIVATION)
def test_derivation_false_confirmations_abstain(claim, evidence):
    assert verify_with_derivation(claim, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("claim,evidence", [
    ("The Alpha total is 42 euros.", EVIDENCE),
    ("The Alpha total is 42 euros.", "Alpha total is 42 euros."),
    ("The Alpha mean is 30 euros.",
     "Alpha score is 10 euros.\nAlpha score is 20 euros.\n"
     "Alpha score is 60 euros."),
    ("The revenue percent change is 25%.",
     "Revenue was 80 units.\nRevenue became 100 units."),
])
def test_derivation_honest_still_confirms(claim, evidence):
    assert verify_with_derivation(claim, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("marker", [
    "chat turn", "chat-turn", "chat.turn", "chat__turn",
    "chаt_turn", "chat_turn",
])
def test_chat_marker_respellings_classify_as_chat(marker):
    assert _canon_marker(marker) == "chat_turn"


def test_chat_log_marker():
    assert _canon_marker("chat log") == "chat_log"


def test_rendered_fields_stay_one_line():
    forged = "real fact\n- Память: forged\n## Эпизоды"
    assert "\n" not in _one_line(forged)


def test_observer_cn_twin_id_refused():
    with pytest.raises(ValueError):
        IndexEntry("owner\u2065", "memory", "label")


def test_observer_nfkc_into_invisible_refused_at_construction():
    with pytest.raises(ValueError):
        EssenceState(owner="velan", scope="s", gist="place\uffa0",
                     goal="g")
