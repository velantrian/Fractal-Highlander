"""Ninth-wave axes: colours/materials, RU nominative kinship,
ё-form poles, today and event/concept antonyms.

Probed 2026-12-16 after rechecking waves 7-8 (591 passed):
108 candidate pairs, 64 CONFIRMED falsely in at least one layer
(red/blue, gold/silver, мать/отец, брат/сестра, живой/мёртвый,
тяжёлый/лёгкий, today/tomorrow, war/peace, birth/death,
question/answer, past/future, правда/ложь in tier-1, ...).
Closed attribute sets and antonym poles are now labels in both
vocabularies; a flip or a dropped pole abstains, honest claims
confirm. Generic open-class nouns (dog/cat, book/film, song/poem,
city/village, sea/mountain) remain unlabelled by design: no
finite dictionary closes them, that needs the semantic verifier.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("red", "blue"), ("green", "yellow"), ("black", "white"),
    ("orange", "purple"), ("pink", "brown"), ("grey", "white"),
    ("красный", "синий"), ("зелёный", "жёлтый"),
    ("чёрный", "белый"), ("оранжевый", "фиолетовый"),
    ("розовый", "коричневый"), ("серый", "белый"),
    ("gold", "silver"), ("copper", "bronze"),
    ("золото", "серебро"), ("медь", "бронза"),
    ("wood", "iron"), ("glass", "plastic"),
    ("железо", "стекло"), ("пластик", "железо"),
    ("мать", "отец"), ("брат", "сестра"), ("сын", "дочь"),
    ("муж", "жена"), ("врач", "учитель"), ("ученик", "пациент"),
    ("adult", "child"), ("взрослый", "ребёнок"),
    ("живой", "мёртвый"), ("открытый", "закрытый"),
    ("бесплатный", "платный"), ("светлый", "тёмный"),
    ("тяжёлый", "лёгкий"),
    ("correct", "wrong"), ("правильный", "неправильный"),
    ("mandatory", "optional"), ("обязательный", "необязательный"),
    ("legal", "illegal"), ("законный", "незаконный"),
    ("guilty", "innocent"), ("виновный", "невиновный"),
    ("war", "peace"), ("война", "мир"),
    ("birth", "death"), ("рождение", "смерть"),
    ("wedding", "divorce"), ("свадьба", "развод"),
    ("arrival", "departure"), ("прибытие", "отправление"),
    ("entrance", "exit"), ("вход", "выход"),
    ("question", "answer"), ("вопрос", "ответ"),
    ("problem", "solution"), ("проблема", "решение"),
    ("cause", "effect"), ("причина", "следствие"),
    ("theory", "practice"), ("теория", "практика"),
    ("past", "future"), ("прошлое", "будущее"),
    ("memory", "forgetting"), ("память", "забвение"),
    ("today", "tomorrow"), ("сегодня", "завтра"),
    ("сегодня", "вчера"), ("tomorrow", "today"),
    ("истина", "ложь"), ("правда", "ложь"),
    ("circle", "square"), ("круг", "квадрат"),
    ("sun", "moon"), ("солнце", "луна"),
]

FLIPS = [
    (f"10 {a} were counted in Hamburg.",
     f"10 {b} were counted in Hamburg.") for a, b in _PAIRS
] + [
    ("10 red were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 мать were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 war were counted in Hamburg.",
     "10 were counted in Hamburg."),
    ("10 правда were counted in Hamburg.",
     "10 were counted in Hamburg."),
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("red", "gold", "мать", "сегодня", "war", "правда",
              "красный", "сегодня", "забвение", "circle")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave9_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave9_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave9_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave9_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave9_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave9_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
