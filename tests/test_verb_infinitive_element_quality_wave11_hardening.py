"""Eleventh-wave axes: verb base/infinitive forms, elements,
states of matter, chess pieces, card suits and remaining
everyday quality antonyms.

Probed 2026-12-16 after rechecking the latest closed classes
(wave10, graphrag negation clause-scope/german, backup
directory modes, wave9: 536 passed): 130 candidate pairs,
59 CONFIRMED falsely in at least one layer, most in all
three. Root pattern: past/participle forms were labelled
(added/removed, included/excluded, won/lost, accepted/
rejected, sent/received, bought/sold) while base and RU
infinitive forms were not (add/remove, include/exclude,
купить/продать, выиграть/проиграть, принять/отклонить,
отправить/получить, открыть/закрыть, начать/закончить,
увеличить/уменьшить), and whole verb axes were missing
(teach/learn, remember/forget, love/hate, agree/disagree,
allow/forbid, connect/disconnect, lock/unlock,
upload/download, push/pull), as were closed sets (earth/
air, fire/water, solid/liquid/gas, rook/bishop,
knight/pawn, hearts/spades, clubs/diamonds, мажор/минор)
and quality poles (urban/rural, ancient/modern, general/
specific, smooth/rough, deep/shallow, wide/narrow,
ready/unready, necessary/unnecessary, formal/informal).
"like"/"show"/"земля"/"разрешает" stay unlabelled (ubiquitous
in honest rewording; neighbour regressions proved it); the
marked poles dislike/hide/скрыть/воздух/запрещает alone make
those flips abstain. Synced between answer_verifier and
verifier; derivation shares the answer vocabulary.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("approve", "deny"), ("add", "remove"), ("create", "delete"),
    ("teach", "learn"), ("remember", "forget"), ("love", "hate"),
    ("like", "dislike"), ("agree", "disagree"),
    ("allow", "forbid"), ("include", "exclude"),
    ("connect", "disconnect"), ("lock", "unlock"),
    ("upload", "download"), ("push", "pull"), ("hide", "show"),
    ("купить", "продать"), ("выиграть", "проиграть"),
    ("принять", "отклонить"), ("разрешить", "запретить"),
    ("увеличить", "уменьшить"), ("добавить", "удалить"),
    ("отправить", "получить"), ("помнить", "забыть"),
    ("любить", "ненавидеть"), ("включить", "выключить"),
    ("открыть", "закрыть"), ("начать", "закончить"),
    ("third", "fourth"), ("второй", "третий"),
    ("earth", "air"), ("земля", "воздух"), ("огонь", "вода"),
    ("solid", "liquid"), ("liquid", "gas"),
    ("твёрдый", "жидкий"),
    ("rook", "bishop"), ("knight", "pawn"), ("ладья", "слон"),
    ("hearts", "spades"), ("clubs", "diamonds"),
    ("черви", "пики"), ("мажор", "минор"),
    ("urban", "rural"), ("городской", "сельский"),
    ("ancient", "modern"), ("древний", "современный"),
    ("general", "specific"), ("главный", "второстепенный"),
    ("smooth", "rough"), ("гладкий", "шершавый"),
    ("deep", "shallow"), ("wide", "narrow"),
    ("широкий", "узкий"),
    ("ready", "unready"), ("готовый", "неготовый"),
    ("necessary", "unnecessary"), ("нужный", "ненужный"),
    ("formal", "informal"), ("официальный", "неофициальный"),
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
    for u in ("add", "earth", "deep", "купить", "formal")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("add", "earth", "deep", "купить", "formal",
              "dislike", "hide", "твёрдый", "главный")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave11_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave11_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave11_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave11_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave11_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave11_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
