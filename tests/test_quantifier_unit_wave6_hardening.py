"""Sixth-wave axes: quantifier/frequency/superlative poles and units.

Probed 2026-12-16: 31/49 cases CONFIRMED in at least one layer --
tier-1 lacked the quantifier and before/after vocabulary answer
already had ("all 10" on "some 10", "все/каждый" on "некоторые",
RU после on до) and the word forms of currency/measure units
("10 euros" on "10 dollars", "10 meters" on "10 feet"); both
vocabularies lacked frequency/superlative poles (always/sometimes,
earliest/latest, highest/lowest, best/worst, всегда/иногда,
первые/последние, лучшие/худшие); answer confirmed "10 liters" on
"10 gallons" (only percent carried a unit label); derivation
dropped short units from paraphrase anchors ("10 km" on
"10 miles", "10 kg" on "10 pounds").

Each pole/unit is a label in both vocabularies (derivation shares
the answer one); a flip, an invented pole/unit or a dropped one
abstains, honest same-pole/synonym-unit claims still confirm.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_UNITS = [
    ("euros", "dollars"), ("euros", "pounds"), ("dollars", "rubles"),
    ("евро", "долларов"), ("рублей", "евро"), ("фунтов", "евро"),
    ("km", "miles"), ("kilometers", "miles"), ("meters", "feet"),
    ("metres", "feet"), ("kg", "pounds"), ("kilograms", "pounds"),
    ("liters", "gallons"), ("hours", "days"), ("minutes", "hours"),
    ("seconds", "minutes"), ("days", "weeks"), ("months", "years"),
    ("км", "миль"), ("километров", "миль"), ("метров", "футов"),
    ("кг", "фунтов"), ("килограммов", "фунтов"), ("литров", "галлонов"),
    ("часов", "дней"), ("минут", "часов"), ("секунд", "минут"),
    ("дней", "недель"), ("месяцев", "лет"), ("граммов", "килограммов"),
    ("grams", "kilograms"), ("centimeters", "meters"),
    ("сантиметров", "метров"), ("тонн", "килограммов"),
    ("tons", "kilograms"),
]

# (answer, evidence)
FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _UNITS
] + [
    ("All 10 people attended in Hamburg.",
     "Some 10 people attended in Hamburg."),
    ("Every 10 people attended in Hamburg.",
     "Some 10 people attended in Hamburg."),
    ("10 people always attend in Hamburg.",
     "10 people sometimes attend in Hamburg."),
    ("10 people never attend in Hamburg.",
     "10 people sometimes attend in Hamburg."),
    ("The earliest 10 people attended in Hamburg.",
     "The latest 10 people attended in Hamburg."),
    ("The highest 10 scores were listed in Hamburg.",
     "The lowest 10 scores were listed in Hamburg."),
    ("The best 10 scores were listed in Hamburg.",
     "The worst 10 scores were listed in Hamburg."),
    ("Все 10 человек пришли в Гамбурге.",
     "Некоторые 10 человек пришли в Гамбурге."),
    ("Каждый из 10 человек пришёл в Гамбурге.",
     "Некоторые из 10 человек пришли в Гамбурге."),
    ("10 человек всегда приходят в Гамбурге.",
     "10 человек иногда приходят в Гамбурге."),
    ("Первые 10 человек пришли в Гамбурге.",
     "Последние 10 человек пришли в Гамбурге."),
    ("Лучшие 10 результатов в Гамбурге.",
     "Худшие 10 результатов в Гамбурге."),
    ("10 people attended before noon in Hamburg.",
     "10 people attended after noon in Hamburg."),
    ("10 человек пришли до полудня в Гамбурге.",
     "10 человек пришли после полудня в Гамбурге."),
    # Pole/unit invented or dropped is not the same fact either way.
    ("10 people always attend in Hamburg.",
     "10 people attend in Hamburg."),
    ("10 km were covered in Hamburg.",
     "10 were covered in Hamburg."),
]

HONEST = [
    ("10 km were covered in Hamburg.",
     "10 kilometers were covered in Hamburg."),
    ("10 people always attend in Hamburg.",
     "10 people always attend in Hamburg."),
    ("All 10 people attended in Hamburg.",
     "All 10 people attended in Hamburg."),
    ("10 euros were counted in Hamburg.",
     "10 euros were counted in Hamburg."),
    ("Первые 10 человек пришли в Гамбурге.",
     "Первые 10 человек пришли в Гамбурге."),
    ("10 литров в Гамбурге.", "10 литров в Гамбурге."),
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave6_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave6_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave6_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave6_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave6_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave6_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
