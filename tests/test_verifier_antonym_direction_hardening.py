"""Antonym/direction flips that kept every digit and stem.

Probed 2026-12-16: 18/26 meaning-flipped answers CONFIRMED tier-1 —
rose->fell, increased->decreased, north->south, left->right,
above->below, bought->sold, open->closed, first->last,
tomorrow->yesterday, half->double, older->younger, over->under,
must->may, inside->outside and the Russian equivalents. The critical
tokens compared numbers/units/comparators but no direction axis, so
the flipped word was just one stem among many. Direction words are
now critical tokens of their own: a flip, an invented direction, or
dropping every direction abstains; keeping the same direction
(including by synonym: rose/increased, вырос/увеличился) confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source, extract_critical

V = HighlanderVerifier()


def verdict(source: str, answer: str) -> str:
    return V.verify_quote_answer(answer, source, [Source("s1", source)]).status


FLIPPED = [
    ("The price rose to 100 euros in Hamburg.",
     "The price fell to 100 euros in Hamburg."),
    ("Revenue increased by 10 percent this year.",
     "Revenue decreased by 10 percent this year."),
    ("The office is north of Hamburg station.",
     "The office is south of Hamburg station."),
    ("The office is east of Hamburg station.",
     "The office is west of Hamburg station."),
    ("Turn left at the station in Hamburg.",
     "Turn right at the station in Hamburg."),
    ("The temperature is above 20 degrees today.",
     "The temperature is below 20 degrees today."),
    ("Velan bought the house in Hamburg.",
     "Velan sold the house in Hamburg."),
    ("The gate is open at the station.",
     "The gate is closed at the station."),
    ("Velan was first in the race in Hamburg.",
     "Velan was last in the race in Hamburg."),
    ("The meeting is tomorrow in Hamburg.",
     "The meeting was yesterday in Hamburg."),
    ("Half of the 100 users attended.",
     "Double the 100 users attended."),
    ("The older brother lives in Hamburg city.",
     "The younger brother lives in Hamburg city."),
    ("The limit is over 100 users today.",
     "The limit is under 100 users today."),
    ("Velan must submit the report today.",
     "Velan may submit the report today."),
    ("The result is inside the range of 100.",
     "The result is outside the range of 100."),
    ("Доход вырос на 10 процентов за год.",
     "Доход упал на 10 процентов за год."),
    ("Офис находится севернее вокзала Гамбурга.",
     "Офис находится южнее вокзала Гамбурга."),
    ("Встреча будет завтра в Гамбурге.",
     "Встреча была вчера в Гамбурге."),
    ("Цена выше 100 евро в Гамбурге.",
     "Цена ниже 100 евро в Гамбурге."),
    ("Велан купил дом в Гамбурге вчера.",
     "Велан продал дом в Гамбурге вчера."),
    ("Ворота открыты у вокзала в Гамбурге.",
     "Ворота закрыты у вокзала в Гамбурге."),
    # Direction invented in the answer, absent from the source.
    ("The price is 100 euros in Hamburg.",
     "The price rose to 100 euros in Hamburg."),
    # Direction dropped entirely from the answer.
    ("The price rose to 100 euros in Hamburg.",
     "The price is 100 euros in Hamburg."),
]

HONEST = [
    ("The price rose to 100 euros in Hamburg.",
     "The price rose to 100 euros in Hamburg."),
    ("Revenue increased by 10 percent this year.",
     "Revenue increased by 10 percent."),
    ("The office is north of Hamburg station.",
     "The office is north of the station."),
    ("Доход вырос на 10 процентов за год.",
     "Доход вырос на 10 процентов."),
    # Same axis, synonym wording: rose and increased are both dir:up.
    ("The price rose to 100 euros in Hamburg.",
     "The price increased to 100 euros in Hamburg."),
    ("Доход вырос на 10 процентов за год.",
     "Доход увеличился на 10 процентов за год."),
    # Ordinary prose without direction words is untouched.
    ("Velan attended the meeting in Hamburg.",
     "Velan attended the meeting."),
]


@pytest.mark.parametrize("source,answer", FLIPPED)
def test_antonym_flip_abstains(source, answer):
    assert verdict(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", HONEST)
def test_same_direction_still_confirms(source, answer):
    assert verdict(source, answer) == "CONFIRMED"


def test_extract_critical_direction_fields():
    tok = extract_critical("Revenue rose north of Hamburg tomorrow")
    assert tok.directions == frozenset(
        {"dir:up", "dir:north", "dir:tomorrow"})
    assert extract_critical("ordinary prose here").directions == frozenset()
