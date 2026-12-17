"""Seventh-wave axes/units: comparatives, period frequency,
majority/many/few and the next ring of currency/measure units.

Probed 2026-12-16 after rechecking the sixth wave (476 passed):
comparatives (bigger/smaller, longer/shorter, hotter/colder,
faster/slower, better/worse, RU длиннее/короче, лучше/хуже),
period frequency (daily/weekly/monthly/annually, ежедневно/
еженедельно, frequently/seldom), majority/minority and
большинство/меньшинство, many/few, and units outside the wave-6
vocabulary (yen/yuan, francs/krona, watts/volts, hectares/acres,
bytes/bits, megabytes/gigabytes, decades/centuries, nights/days)
CONFIRMED falsely in at least one layer; dropped units
("10 tenge/cents/permille" on bare "10") confirmed too.

Each pole/unit is a label in both vocabularies (derivation shares
the answer one; tier-1 also canonises the units for numeric
pairs); a flip, an invented pole/unit or a dropped one abstains,
honest same-pole claims still confirm. RU раньше/позже and
выше/ниже stay with the outdated/bound layers.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("yen", "yuan"), ("francs", "krona"), ("zloty", "hryvnia"),
    ("tenge", "rubles"), ("cents", "euros"), ("kopecks", "rubles"),
    ("копеек", "рублей"), ("иен", "юаней"), ("франков", "крон"),
    ("watts", "volts"), ("kilowatts", "watts"), ("ватт", "вольт"),
    ("киловатт", "ватт"), ("hectares", "acres"), ("гектаров", "акров"),
    ("bytes", "bits"), ("байт", "бит"), ("megabytes", "gigabytes"),
    ("мегабайт", "гигабайт"), ("permille", "percent"),
    ("промилле", "процентов"), ("decades", "centuries"),
    ("десятилетий", "веков"), ("nights", "days"), ("ночей", "дней"),
    ("milligrams", "grams"), ("ounces", "grams"),
    ("inches", "centimeters"), ("yards", "meters"),
    ("knots", "kilometers"), ("frequently", "seldom"),
    ("daily", "weekly"), ("weekly", "monthly"),
    ("monthly", "annually"), ("ежедневно", "еженедельно"),
    ("большинство", "меньшинство"), ("majority", "minority"),
    ("many", "few"), ("bigger", "smaller"), ("longer", "shorter"),
    ("wider", "narrower"), ("deeper", "shallower"),
    ("heavier", "lighter"), ("hotter", "colder"),
    ("richer", "poorer"), ("stronger", "weaker"),
    ("больше", "меньше"), ("длиннее", "короче"),
    ("faster", "slower"), ("earlier", "later"),
    ("nearer", "farther"), ("better", "worse"),
    ("cheaper", "pricier"), ("brighter", "darker"),
    ("быстрее", "медленнее"), ("лучше", "хуже"),
    ("дороже", "дешевле"),
]

FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _PAIRS
] + [
    # Pole/unit invented or dropped is not the same fact either way.
    ("10 tenge were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 cents were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 permille were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 daily were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 bigger were counted in Hamburg.",
     "10 were counted in Hamburg."),
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("yen", "watts", "daily", "bigger", "большинство",
              "megabytes", "frequently", "majority")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave7_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave7_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave7_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave7_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave7_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave7_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
