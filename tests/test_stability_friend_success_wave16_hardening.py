"""Sixteenth-wave axes: stability/friend/success poles.

Probed 2026-12-16 after rechecking the latest closed
classes (wave13/14/15 + late_writes: 1061 passed):
107 candidate pairs, 176/214 flips CONFIRMED falsely
in at least one layer (stable/unstable, regular/
irregular, superior/inferior, top/bottom, forward/
backward, national/international, debit/credit, asset/
liability, customer/vendor, emperor/empress, heaven/
hell, angel/demon, attack/defense, friend/enemy, joy/
sorrow, happiness/sadness, pleasure/pain, hope/despair,
success/failure, fact/opinion, reality/fantasy,
weekday/weekend, island/mainland, busy/idle, frozen/
melted, accurate/inaccurate, similar/dissimilar,
equal/unequal, together/alone, immigration/emigration,
revenue/cost and the RU/DE equivalents).
Closed at the root in the synced answer_verifier +
verifier dictionaries (derivation shares the answer
vocabulary). Ubiquitous poles stay unlabelled (fact,
hope, revenue, credit/кредит, normal, regular, ordinary,
similar/похожий/ähnlich, точный/genau, gleich, busy,
together/вместе, обычный, один, life/leben/жизнь);
the labelled partner abstains the flip both ways.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("stable", "unstable"), ("regular", "irregular"),
    ("normal", "abnormal"), ("ordinary", "extraordinary"),
    ("superior", "inferior"), ("top", "bottom"),
    ("forward", "backward"), ("local", "global"),
    ("national", "international"), ("debit", "credit"),
    ("asset", "liability"), ("deposit", "withdrawal"),
    ("customer", "vendor"), ("emperor", "empress"),
    ("heaven", "hell"), ("angel", "demon"),
    ("life", "death"), ("attack", "defense"),
    ("friend", "enemy"), ("joy", "sorrow"),
    ("happiness", "sadness"), ("pleasure", "pain"),
    ("hope", "despair"), ("success", "failure"),
    ("fact", "opinion"), ("reality", "fantasy"),
    ("weekday", "weekend"), ("island", "mainland"),
    ("married", "divorced"), ("busy", "idle"),
    ("occupied", "vacant"), ("frozen", "melted"),
    ("accurate", "inaccurate"),
    ("identical", "different"), ("similar", "dissimilar"),
    ("equal", "unequal"), ("together", "alone"),
    ("single", "multiple"),
    ("immigration", "emigration"), ("revenue", "cost"),
    ("стабильный", "нестабильный"),
    ("обычный", "необычный"), ("верх", "низ"),
    ("вперёд", "назад"), ("местный", "глобальный"),
    ("национальный", "международный"),
    ("дебет", "кредит"), ("актив", "пассив"),
    ("клиент", "продавец"),
    ("император", "императрица"), ("рай", "ад"),
    ("ангел", "демон"), ("жизнь", "смерть"),
    ("атака", "оборона"), ("друг", "враг"),
    ("радость", "печаль"), ("счастье", "несчастье"),
    ("удовольствие", "боль"), ("надежда", "отчаяние"),
    ("успех", "неудача"), ("факт", "мнение"),
    ("реальность", "фантазия"), ("будний", "выходной"),
    ("остров", "материк"), ("женатый", "разведённый"),
    ("занятый", "свободный"),
    ("замороженный", "растаявший"),
    ("точный", "неточный"), ("одинаковый", "разный"),
    ("похожий", "непохожий"), ("равный", "неравный"),
    ("вместе", "поодиночке"), ("один", "множество"),
    ("иммиграция", "эмиграция"), ("доход", "расход"),
    ("stabil", "instabil"),
    ("regelmäßig", "unregelmäßig"),
    ("normal", "abnormal"), ("oben", "unten"),
    ("vorwärts", "rückwärts"), ("lokal", "global"),
    ("national", "international"),
    ("kunde", "verkäufer"), ("kaiser", "kaiserin"),
    ("himmel", "hölle"), ("engel", "dämon"),
    ("leben", "tod"), ("angriff", "verteidigung"),
    ("freund", "feind"), ("freude", "trauer"),
    ("glück", "unglück"), ("vergnügen", "schmerz"),
    ("hoffnung", "verzweiflung"),
    ("erfolg", "misserfolg"), ("tatsache", "meinung"),
    ("wirklichkeit", "fantasie"),
    ("werktag", "wochenende"), ("insel", "festland"),
    ("verheiratet", "geschieden"),
    ("beschäftigt", "frei"),
    ("gefroren", "geschmolzen"), ("genau", "ungenau"),
    ("gleich", "verschieden"), ("ähnlich", "unähnlich"),
    ("einzeln", "mehrfach"),
    ("einwanderung", "auswanderung"),
    ("einnahme", "ausgabe"),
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
    for u in ("unstable", "friend", "success", "global",
              "divorced", "vacant", "multiple", "identical",
              "друг", "успех", "глобальный", "разведённый",
              "freund", "erfolg", "global", "geschieden",
              "withdrawal", "despair", "opinion", "cost")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("stable", "friend", "success", "fact",
              "hope", "cost", "credit", "normal",
              "regular", "together", "busy", "life",
              "друг", "успех", "факт", "надежда",
              "кредит", "обычный", "вместе", "один",
              "freund", "erfolg", "tatsache", "hoffnung",
              "gleich", "genau", "leben", "global")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave16_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave16_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave16_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave16_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave16_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave16_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
