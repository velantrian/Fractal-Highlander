"""Tenth-wave axes: closed geographic/astronomic/language sets,
RU royal/gender roles and everyday quality antonyms.

Probed 2026-12-16 after rechecking the latest closed classes
(graphrag negation clause-scope, backup directory modes, wave9:
390 passed): 122 candidate pairs, 56 CONFIRMED falsely in at
least one layer, most in all three (europe/asia, mars/venus,
english/german, northeast/southwest, prince/princess,
мальчик/девочка, good/bad, same/different, honest/dishonest,
clockwise/counterclockwise, хороший/плохой, ...). Cardinal
compass points were already labelled; the intercardinal
compounds, continents, oceans, planets and languages were not.
Closed sets and antonym poles are now labels in both
vocabularies; a flip or a dropped pole abstains, honest claims
confirm. Generic open-class nouns stay unlabelled by design:
that needs the semantic verifier.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("northeast", "southwest"), ("northwest", "southeast"),
    ("europe", "asia"), ("africa", "america"), ("europe", "africa"),
    ("европа", "азия"), ("африка", "америка"), ("австралия", "европа"),
    ("atlantic", "pacific"), ("indian", "arctic"),
    ("mars", "venus"), ("jupiter", "saturn"), ("mercury", "neptune"),
    ("марс", "венера"), ("юпитер", "сатурн"), ("меркурий", "нептун"),
    ("english", "german"), ("russian", "french"),
    ("spanish", "italian"), ("английский", "немецкий"),
    ("русский", "французский"), ("испанский", "итальянский"),
    ("prince", "princess"), ("actor", "actress"),
    ("мальчик", "девочка"), ("король", "королева"),
    ("принц", "принцесса"),
    ("inner", "outer"), ("позитивный", "негативный"),
    ("direct", "indirect"), ("прямой", "косвенный"),
    ("honest", "dishonest"), ("честный", "нечестный"),
    ("polite", "rude"), ("вежливый", "грубый"),
    ("thick", "thin"), ("толстый", "тонкий"),
    ("good", "bad"), ("хороший", "плохой"),
    ("истинный", "ложный"),
    ("same", "different"), ("одинаковый", "разный"),
    ("присутствующий", "отсутствующий"),
    ("useful", "useless"), ("полезный", "бесполезный"),
    ("important", "unimportant"), ("важный", "неважный"),
    ("natural", "artificial"), ("естественный", "искусственный"),
    ("real", "fake"), ("настоящий", "фальшивый"),
    ("clockwise", "counterclockwise"),
    ("serious", "funny"), ("серьёзный", "смешной"),
    ("brave", "cowardly"), ("смелый", "трусливый"),
]

FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _PAIRS
] + [
    (f"10 {u} were counted in Hamburg.",
     "10 were counted in Hamburg.")
    for u in ("europe", "mars", "english", "good", "same")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("europe", "mars", "english", "хороший", "same",
              "clockwise", "королева", "серьёзный")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave10_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave10_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave10_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave10_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave10_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave10_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
