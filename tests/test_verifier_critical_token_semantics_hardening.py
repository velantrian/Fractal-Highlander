"""Critical-token semantics: meaning flips that kept every digit.

Probed 2026-12-16: 23/25 meaning-flipped answers CONFIRMED tier-1 —
a.m.->p.m., kilometres->miles, seconds->minutes, Celsius->Fahrenheit,
five->six / пять->шесть, million->billion, scheduled/intends/собирается
dropped into fact, refuted/опроверг dropped, only/at-least/более flipped
or dropped, December->January, понедельник->вторник. Fixed in
extract_critical (expanded units, times, comparators, calendar words,
number words) plus modality/negation cue sets. Honest paraphrases with
the same critical tokens must still confirm.
"""
import pytest

from core.verifier import HighlanderVerifier, Source, extract_critical

V = HighlanderVerifier()


def verdict(source: str, answer: str) -> str:
    return V.verify_quote_answer(answer, source, [Source("s1", source)]).status


FLIPPED = [
    ("The meeting starts at 12:30 a.m. in Hamburg.",
     "The meeting starts at 12:30 p.m. in Hamburg."),
    ("The meeting starts at 12:30 in Hamburg.",
     "The meeting starts at 12:30 p.m. in Hamburg."),
    ("The road is 5 kilometres long.", "The road is 5 miles long."),
    ("The road is 5 km long.", "The road is 5 miles long."),
    ("The tank holds 10 litres of water.",
     "The tank holds 10 gallons of water."),
    ("The delay is 30 seconds for the train.",
     "The delay is 30 minutes for the train."),
    ("The delay is 30 sec for the train.",
     "The delay is 30 min for the train."),
    ("Задержка поезда составляет 30 секунд.",
     "Задержка поезда составляет 30 минут."),
    ("The temperature is 20 degrees Celsius today.",
     "The temperature is 20 degrees Fahrenheit today."),
    ("Five people attended the meeting in Hamburg.",
     "Six people attended the meeting in Hamburg."),
    ("Пять человек пришли на встречу в Гамбурге.",
     "Шесть человек пришли на встречу в Гамбурге."),
    ("The budget is five million euros for the project.",
     "The budget is five billion euros for the project."),
    ("Бюджет проекта составляет пять миллионов евро.",
     "Бюджет проекта составляет пять миллиардов евро."),
    ("The launch is scheduled for Monday in Hamburg.",
     "The launch happened on Monday in Hamburg."),
    ("The team intends to launch the product in Hamburg.",
     "The team launched the product in Hamburg."),
    ("Команда собирается запустить продукт в Гамбурге.",
     "Команда запустила продукт в Гамбурге."),
    ("The report was refuted by the committee in Hamburg.",
     "The report was confirmed by the committee in Hamburg."),
    ("Комитет опроверг доклад в Гамбурге.",
     "Комитет подтвердил доклад в Гамбурге."),
    ("Only Velan attended the meeting in Hamburg.",
     "Velan and Karif attended the meeting in Hamburg."),
    ("At least 100 people attended the meeting.",
     "At most 100 people attended the meeting."),
    ("Более 100 человек пришли на встречу.",
     "Менее 100 человек пришли на встречу."),
    ("The deadline is 1 December 2026 for the application.",
     "The deadline is 1 January 2026 for the application."),
    ("Встреча будет в понедельник в Гамбурге.",
     "Встреча будет во вторник в Гамбурге."),
    ("Срок подачи — 1 декабря 2026 года.",
     "Срок подачи — 1 января 2026 года."),
]

HONEST = [
    ("The meeting starts at 12:30 a.m. in Hamburg.",
     "The meeting starts at 12:30 a.m. in Hamburg."),
    ("The road is 5 kilometres long.", "The road is 5 km long."),
    ("Five people attended the meeting in Hamburg.",
     "Five people attended the meeting."),
    ("At least 100 people attended the meeting.",
     "At least 100 people attended."),
    ("The budget is €12 for the project.",
     "The budget is 12 euros for the project."),
    ("Команда собирается запустить продукт в Гамбурге.",
     "Команда собирается запустить продукт."),
    ("The delay is 30 seconds for the train.",
     "The delay is 30 sec for the train."),
]


@pytest.mark.parametrize("source,answer", FLIPPED)
def test_meaning_flip_abstains(source, answer):
    assert verdict(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", HONEST)
def test_honest_paraphrase_still_confirms(source, answer):
    assert verdict(source, answer) == "CONFIRMED"


def test_extract_critical_new_fields():
    tok = extract_critical("At least five million at 12:30 p.m. on Monday")
    assert tok.times == frozenset({"12:30pm"})
    assert tok.comparators == frozenset({"at_least"})
    assert "5" in tok.numbers
    assert "million" in tok.units
    assert "weekday:0" in tok.dates


def test_one_is_not_a_number_word():
    # Pronoun/determiner use must not abstain on ordinary prose.
    assert extract_critical("one of the sources").numbers == frozenset()
