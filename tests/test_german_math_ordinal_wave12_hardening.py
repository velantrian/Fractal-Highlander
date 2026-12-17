"""Twelfth-wave axes: German, math/geometry/grammar closed
sets and ordinals past fourth.

Probed 2026-12-16 after rechecking the latest closed
classes (wave10/11, graphrag negation clause-scope/german/
phrase-boundary, backup directory modes: 702 passed): 136
candidate pairs, 95 CONFIRMED falsely in at least one
layer, most in all three. Root pattern: German was wholly
unlabelled (groß/klein, schnell/langsam, offen/
geschlossen, montag/dienstag, januar/februar, norden/
süden, kaufen/verkaufen, erlaubt/verboten, könig/königin,
immer/nie, alle/keine) and both tokeniser alphabets
([a-zа-яё] in answer_verifier, [a-zа-я] in
derivation_verifier) split umlaut words (groß->gro,
süden->s+den, möglich->m+glich), so no German label could
ever match even if added. Math/geometry/grammar closed
sets (sum/difference, numerator/denominator, even/odd,
prime/composite, parallel/perpendicular, horizontal/
vertical, convex/concave, finite/infinite, discrete/
continuous, singular/plural, masculine/feminine), role
pairs (client/server, input/output, отправитель/
получатель, автор/читатель), indoor/outdoor, upstairs/
downstairs, foreground/background and ordinals past fourth
(fifth/sixth, пятый/шестой, erster/zweiter) flipped
silently too. German poles reuse the EN/RU labels
(groß=dir:big); ß and ss spellings both listed (tier-1
casefolds ß->ss). Ubiquitous/polysemous partners stay
unlabelled (alt=EN alt, arm=EN arm, tag=EN tag, hell=EN
hell, gut=EN gut, по, простое=simple, единственное=only,
stadt/dorf open nouns like city/village); the marked
partner alone abstains those flips. Synced between
answer_verifier and verifier; derivation shares the
answer vocabulary.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("groß", "klein"), ("schnell", "langsam"),
    ("jung", "alte"), ("neu", "alte"),
    ("offen", "geschlossen"), ("anfang", "ende"),
    ("montag", "dienstag"), ("januar", "februar"),
    ("norden", "süden"), ("osten", "westen"),
    ("links", "rechts"), ("oben", "unten"),
    ("heiß", "kalt"), ("schlecht", "richtig"),
    ("wahr", "falsch"), ("mehr", "weniger"),
    ("immer", "nie"), ("alle", "keine"),
    ("kaufen", "verkaufen"), ("gewinnen", "verlieren"),
    ("erlaubt", "verboten"), ("nacht", "sommer"),
    ("mann", "frau"), ("könig", "königin"),
    ("erster", "zweiter"), ("hoch", "niedrig"),
    ("stark", "schwach"), ("reich", "krank"),
    ("gesund", "krank"), ("lebendig", "tot"),
    ("öffentlich", "privat"), ("möglich", "unmöglich"),
    ("sicher", "gefährlich"), ("billig", "teuer"),
    ("laut", "leise"), ("dunkel", "trocken"),
    ("trocken", "nass"), ("voll", "leer"),
    ("fertig", "unfertig"), ("wichtig", "unwichtig"),
    ("fifth", "sixth"), ("пятый", "шестой"),
    ("десятый", "девятый"), ("indoor", "outdoor"),
    ("upstairs", "downstairs"), ("наверху", "внизу"),
    ("foreground", "background"), ("передний", "задний"),
    ("average", "median"), ("среднее", "медиана"),
    ("sum", "difference"), ("сумма", "разность"),
    ("product", "quotient"), ("произведение", "частное"),
    ("numerator", "denominator"),
    ("числитель", "знаменатель"),
    ("even", "odd"), ("чётный", "нечётный"),
    ("prime", "composite"), ("acute", "obtuse"),
    ("острый", "тупой"), ("parallel", "perpendicular"),
    ("параллельный", "перпендикулярный"),
    ("horizontal", "vertical"),
    ("горизонтальный", "вертикальный"),
    ("convex", "concave"), ("выпуклый", "вогнутый"),
    ("finite", "infinite"), ("discrete", "continuous"),
    ("дискретный", "непрерывный"),
    ("random", "deterministic"),
    ("случайный", "детерминированный"),
    ("synchronous", "asynchronous"),
    ("синхронный", "асинхронный"),
    ("frontend", "backend"), ("client", "server"),
    ("клиент", "сервер"), ("input", "output"),
    ("ввод", "вывод"), ("отправитель", "получатель"),
    ("автор", "читатель"), ("subject", "object"),
    ("субъект", "объект"), ("активный", "пассивный"),
    ("literal", "figurative"), ("буквальный", "переносный"),
    ("singular", "plural"), ("masculine", "feminine"),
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
    for u in ("groß", "montag", "sum", "fifth", "client")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("groß", "gross", "montag", "süden", "sum",
              "fifth", "client", "möglich", "königin",
              "чётный")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave12_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave12_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave12_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave12_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave12_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave12_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
