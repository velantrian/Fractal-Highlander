"""Fifteenth-wave axes: role/status/mode poles, German
roles and dawn/dusk events.

Probed 2026-12-16 after rechecking the latest closed
classes (wave13/14: 756 passed): 114 candidate pairs,
76/228 flips CONFIRMED falsely in at least one layer
(manual/automatic, analog/digital, wired/wireless,
official/unofficial, primary/secondary, tame/wild,
human/animal/plant, winner/loser, victim/attacker,
guest/host, ручной/автоматический, домашний/дикий,
покупатель/продавец, победитель/проигравший, гость/
хозяин, работодатель/работник, verheiratet/ledig,
manuell/automatisch, freiwillig/pflichtig, männlich/
weiblich, lehrer/schüler, käufer/verkäufer, gast/
gastgeber, gewinner/verlierer, dawn/dusk, sunrise/
sunset, рассвет/закат, sonnenaufgang/sonnenuntergang,
приезд/отъезд, eingang/ausgang, ankunft/abfahrt,
geburt/tod, frage/antwort, ursache/wirkung).
Closed at the root in the synced answer_verifier +
verifier dictionaries (derivation shares the answer
vocabulary). German antwort stays unlabelled (honest
paraphrase starter, cf. wave9 ответ); the labelled
frage pole abstains the flip.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("manual", "automatic"), ("analog", "digital"),
    ("wired", "wireless"), ("official", "unofficial"),
    ("primary", "secondary"), ("tame", "wild"),
    ("human", "animal"), ("plant", "animal"),
    ("winner", "loser"), ("victim", "attacker"),
    ("guest", "host"),
    ("ручной", "автоматический"),
    ("аналоговый", "цифровой"), ("домашний", "дикий"),
    ("покупатель", "продавец"),
    ("победитель", "проигравший"), ("гость", "хозяин"),
    ("работодатель", "работник"),
    ("verheiratet", "ledig"), ("manuell", "automatisch"),
    ("freiwillig", "pflichtig"), ("männlich", "weiblich"),
    ("lehrer", "schüler"), ("käufer", "verkäufer"),
    ("gast", "gastgeber"), ("gewinner", "verlierer"),
    ("dawn", "dusk"), ("sunrise", "sunset"),
    ("рассвет", "закат"), ("восход", "закат"),
    ("sonnenaufgang", "sonnenuntergang"),
    ("приезд", "отъезд"), ("eingang", "ausgang"),
    ("ankunft", "abfahrt"), ("geburt", "tod"),
    ("frage", "antwort"), ("ursache", "wirkung"),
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
    for u in ("manual", "digital", "winner", "guest",
              "ручной", "покупатель", "lehrer", "dawn",
              "рассвет", "frage")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("manual", "digital", "winner", "guest",
              "official", "primary", "human", "ручной",
              "покупатель", "гость", "lehrer", "dawn",
              "рассвет", "frage", "antwort", "eingang")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave15_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave15_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave15_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave15_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave15_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave15_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
