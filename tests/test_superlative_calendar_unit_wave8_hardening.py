"""Eighth-wave axes/units: superlatives, calendar, degree and the
next ring of measure/count units.

Probed 2026-12-16 after rechecking waves 6-7 + Observer morphology
(506 passed): superlatives (biggest/smallest, oldest/youngest,
fastest/slowest, RU большийший/наименьший, ближайший/дальнейший),
weekdays and bare months (monday/tuesday, january/february,
понедельник/вторник, январь/февраль), spring/autumn, noon/midnight,
front/back, degree/certainty (extremely/barely, exactly/
approximately, likely/unlikely), sequence (initial/final,
beginning/ending, начало/конец) and units outside the wave-7
vocabulary (dinars/dirhams, pints/barrels, newtons/joules,
pascals/bars, kelvin/celsius, frames, pages/chapters, floors/rooms,
seats/rows, pairs/pieces, fortnights) CONFIRMED falsely in at
least one layer; dropped poles/units confirmed too.

Each pole/unit is a label in both vocabularies (derivation shares
the answer one; tier-1 also canonises the units for numeric
pairs); a flip, an invented pole/unit or a dropped one abstains,
honest same-pole claims still confirm. EN may/march/spring/stone stay excluded
(modal/verb/source/material polysemy), pure intensifiers
very/очень are not poles.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("biggest", "smallest"), ("largest", "smallest"),
    ("oldest", "youngest"), ("nearest", "farthest"),
    ("fastest", "slowest"), ("strongest", "weakest"),
    ("richest", "poorest"), ("longest", "shortest"),
    ("widest", "narrowest"), ("deepest", "shallowest"),
    ("heaviest", "lightest"), ("hottest", "coldest"),
    ("brightest", "darkest"), ("cheapest", "priciest"),
    ("большийший", "наименьший"), ("высочайший", "низший"),
    ("ближайший", "дальнейший"), ("быстрейший", "медленнейший"),
    ("сильнейший", "слабейший"), ("самый", "наименее"),
    ("monday", "tuesday"), ("wednesday", "thursday"),
    ("friday", "saturday"), ("sunday", "monday"),
    ("понедельник", "вторник"), ("среда", "четверг"),
    ("пятница", "суббота"), ("воскресенье", "понедельник"),
    ("january", "february"), ("april", "june"),
    ("july", "august"), ("september", "october"),
    ("november", "december"),
    ("январь", "февраль"), ("март", "апрель"), ("май", "июнь"),
    ("июль", "август"), ("сентябрь", "октябрь"),
    ("ноябрь", "декабрь"),
    ("весна", "осень"),
    ("noon", "midnight"), ("полдень", "полночь"),
    ("сверху", "снизу"), ("front", "back"), ("спереди", "сзади"),
    ("extremely", "barely"), ("крайне", "слегка"),
    ("almost", "hardly"), ("exactly", "approximately"),
    ("roughly", "exactly"), ("точно", "примерно"),
    ("likely", "unlikely"), ("вероятно", "невероятно"),
    ("initial", "final"), ("начальный", "конечный"),
    ("beginning", "ending"), ("начало", "конец"),
    ("start", "finish"), ("старт", "финиш"),
    ("dinars", "dirhams"), ("динаров", "дирхамов"),
    ("pints", "litres"), ("barrels", "litres"),
    ("пинты", "литры"), ("баррелей", "литров"),
    ("newtons", "joules"), ("ньютонов", "джоулей"),
    ("pascals", "bars"), ("паскалей", "бар"),
    ("kelvin", "celsius"), ("кельвинов", "цельсия"),
    ("fahrenheit", "celsius"), ("фаренгейта", "цельсия"),
    ("frames", "seconds"), ("кадров", "секунд"),
    ("pages", "chapters"), ("страниц", "глав"),
    ("volumes", "pages"), ("томов", "страниц"),
    ("floors", "rooms"), ("этажей", "комнат"),
    ("seats", "rows"), ("мест", "рядов"),
    ("pairs", "pieces"), ("пар", "штук"),
    ("dozens", "hundreds"), ("сотен", "тысяч"),
    ("fortnights", "weeks"), ("четвертей", "половин"),
    ("lire", "euros"),
]

FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _PAIRS
] + [
    # Pole/unit invented or dropped is not the same fact either way.
    ("10 biggest were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 monday were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 autumn were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 dinars were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 likely were counted in Hamburg.",
     "10 were counted in Hamburg."),
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("biggest", "monday", "january", "autumn", "dinars",
              "likely", "pages", "кельвинов", "понедельник",
              "сильнейший")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave8_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave8_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave8_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave8_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave8_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave8_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
