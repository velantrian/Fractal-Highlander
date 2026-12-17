"""Eighteenth-wave axes: health/role/tech/energy poles.

Probed 2026-12-16 after rechecking the latest closed
classes (wave17, settlement, conversation_buffer, llm
context, contracts/gateway label, bootstrap hostile
__class__, erasure_guard token hashes, custom_entities
central confusable: 953 passed): 78 candidate pairs,
70/156 flips CONFIRMED falsely in all three layers
(sober/drunk, vaccinated/unvaccinated, infected/immune,
benign/malignant, systolic/diastolic, artery/vein,
graduate/undergraduate, driver/passenger, takeoff/
landing, software/hardware, encryption/decryption,
solar/nuclear, renewable/fossil, drought/flood,
childhood/adulthood, friendship/rivalry and RU/DE
equivalents; sieg/niederlage lacked won/lost labels).
Closed at the root in the synced answer_verifier +
verifier dictionaries (derivation shares the answer
vocabulary). Open nouns from the probe (bridge/tunnel,
muscle/bone, exam/holiday, lecture/seminar, highway/
sidewalk, harbor/airport, diamond/coal, paper/
cardboard) stay unlabelled by design.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ('sober', 'drunk'), ('vaccinated', 'unvaccinated'),
    ('infected', 'immune'), ('benign', 'malignant'),
    ('systolic', 'diastolic'), ('artery', 'vein'),
    ('graduate', 'undergraduate'),
    ('driver', 'passenger'), ('takeoff', 'landing'),
    ('software', 'hardware'),
    ('encryption', 'decryption'), ('solar', 'nuclear'),
    ('renewable', 'fossil'), ('drought', 'flood'),
    ('childhood', 'adulthood'),
    ('friendship', 'rivalry'),
    ('трезвый', 'пьяный'), ('привитый', 'непривитый'),
    ('заражённый', 'иммунный'),
    ('доброкачественный', 'злокачественный'),
    ('систолический', 'диастолический'),
    ('артерия', 'вена'), ('выпускник', 'студент'),
    ('водитель', 'пассажир'), ('взлёт', 'посадка'),
    ('шифрование', 'расшифровка'),
    ('возобновляемый', 'ископаемый'),
    ('засуха', 'наводнение'), ('детство', 'зрелость'),
    ('дружба', 'соперничество'),
    ('nüchtern', 'betrunken'), ('geimpft', 'ungeimpft'),
    ('infiziert', 'immun'), ('gutartig', 'bösartig'),
    ('systolisch', 'diastolisch'),
    ('arterie', 'vene'), ('absolvent', 'bachelorstudent'),
    ('fahrer', 'passagier'), ('landung', 'takeoff'),
    ('verschlüsselung', 'entschlüsselung'),
    ('erneuerbar', 'fossil'), ('dürre', 'hochwasser'),
    ('kindheit', 'erwachsenenalter'),
    ('freundschaft', 'rivalität'),
    ('sieg', 'niederlage'),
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
    for u in ("sober", "vaccinated", "benign", "artery",
              "driver", "software", "encryption", "solar",
              "drought", "friendship", "трезвый",
              "водитель", "взлёт", "засуха", "geimpft",
              "fahrer", "landung", "dürre", "sieg",
              "niederlage")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("sober", "vaccinated", "benign", "artery",
              "driver", "passenger", "software",
              "encryption", "solar", "drought",
              "friendship", "трезвый", "водитель",
              "пассажир", "взлёт", "засуха", "geimpft",
              "fahrer", "passagier", "landung", "dürre",
              "sieg", "niederlage")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave18_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave18_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave18_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave18_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave18_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave18_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
