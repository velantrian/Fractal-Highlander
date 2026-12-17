"""Thirteenth-wave axes: taste, weather, emotion/state,
shapes, chemical elements, meals, German poles.

Probed 2026-12-16 after rechecking the latest closed
classes (wave12/10, graphrag negation clause-scope,
backup directory modes: 818 passed): 88 candidate pairs,
94/176 flips CONFIRMED falsely in all three layers
(sweet/sour, sunny/rainy, angry/calm, afraid/confident,
triangle/rectangle, hydrogen/oxygen, breakfast/dinner,
süß/sauer, glücklich/traurig, sonnig/regnerisch,
kreis/quadrat, женатый/холостой, thirsty/hungry).
Closed at the root in the synced answer_verifier +
verifier dictionaries (derivation shares the answer
vocabulary). Ubiquitous clear stays unlabelled (cloudy
alone abstains the flip); open instrument/genre nouns
(violin/piano, novel/poem, comedy/tragedy) stay
unlabelled by design, like dog/cat.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("sweet", "sour"), ("sweet", "bitter"),
    ("salty", "sweet"), ("spicy", "mild"),
    ("сладкий", "кислый"), ("сладкий", "горький"),
    ("солёный", "сладкий"),
    ("sunny", "rainy"), ("cloudy", "clear"),
    ("windy", "calm"), ("snowy", "sunny"),
    ("солнечный", "дождливый"), ("облачный", "ясный"),
    ("снежный", "солнечный"),
    ("angry", "calm"), ("afraid", "confident"),
    ("tired", "energetic"),
    ("сердитый", "спокойный"), ("усталый", "бодрый"),
    ("весёлый", "печальный"),
    ("triangle", "rectangle"),
    ("треугольник", "прямоугольник"),
    ("круглый", "квадратный"),
    ("hydrogen", "oxygen"), ("водород", "кислород"),
    ("carbon", "nitrogen"), ("углерод", "азот"),
    ("frühling", "herbst"), ("morgen", "abend"),
    ("süß", "sauer"), ("glücklich", "traurig"),
    ("sonnig", "regnerisch"), ("kreis", "quadrat"),
    ("breakfast", "dinner"), ("завтрак", "ужин"),
    ("lunch", "dinner"), ("обед", "ужин"),
    ("thirsty", "hungry"), ("женатый", "холостой"),
]

FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _PAIRS
] + [
    (f"10 {b} were counted in Hamburg.",
     f"10 {a} were counted in Hamburg.") for a, b in _PAIRS
] + [
    (f"10 {u} were counted in Hamburg.",
     "10 were counted in Hamburg.")
    for u in ("sweet", "sunny", "angry", "triangle",
              "hydrogen", "breakfast", "süß")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("sweet", "sunny", "angry", "triangle",
              "hydrogen", "breakfast", "süß", "glücklich",
              "солёный", "весёлый", "kreis")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave13_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave13_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave13_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave13_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave13_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave13_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
