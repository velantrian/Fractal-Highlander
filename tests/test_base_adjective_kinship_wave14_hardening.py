"""Fourteenth-wave axes: base adjectives, kinship
extensions, German poles, next/previous in tier-1.

Probed 2026-12-16 after rechecking the latest closed
classes (wave12/13, model_policy box/block, memory_import
joiner, migrations/persist, backup directory modes,
graphrag negation clause-scope: 1847 passed): 213
candidate pairs, 144/426 flips CONFIRMED falsely in at
least one layer (raw/cooked, fresh/stale, ripe/unripe,
sharp/blunt, warm/cool, tall/long vs short, high/low,
grandfather/grandmother, uncle/aunt, nephew/niece,
hero/heroine, waiter/waitress, heads/tails, certain/
uncertain, lawful/unlawful, harmless/harmful, noisy/
silent, сырой/варёный, свежий/несвежий, спелый/неспелый,
доступный/недоступный, тёплый/прохладный, высокий/
низкий, длинный/короткий, ранний/поздний, дедушка/
бабушка, дядя/тётя, wach/schlafend, anwesend/abwesend,
sichtbar/unsichtbar, bekannt/unbekannt, schuldig/
unschuldig, roh/gekocht, sauber/schmutzig, frei/
beschäftigt, scharf/stumpf, weich/hart, lang/kurz,
breit/schmal, schwer/leicht, einfach/schwierig, oft/
selten, innen/außen, mutter/vater, sohn/tochter,
bruder/schwester, ehemann/ehefrau, großvater/
großmutter, onkel/tante, tief/flach, dick/dünn).
next/previous and следующий/предыдущий were contrastive-
only in the answer layer; tier-1 confirmed the flip.
Closed at the root in the synced answer_verifier +
verifier dictionaries (derivation shares the answer
vocabulary). Ubiquitous well/able/master/alt and deictics
here/there, up/down, near/far (hier/dort, nah/fern,
здесь/там, близко/далеко) stay unlabelled by design; the
labelled partner abstains the flip where one exists.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ("ill", "well"), ("raw", "cooked"),
    ("fresh", "stale"), ("ripe", "unripe"),
    ("sharp", "blunt"), ("warm", "cool"),
    ("tall", "short"), ("long", "short"),
    ("high", "low"), ("next", "previous"),
    ("grandfather", "grandmother"), ("uncle", "aunt"),
    ("nephew", "niece"), ("hero", "heroine"),
    ("waiter", "waitress"), ("heads", "tails"),
    ("bachelor", "master"), ("certain", "uncertain"),
    ("able", "unable"), ("lawful", "unlawful"),
    ("harmless", "harmful"), ("noisy", "silent"),
    ("бодрствующий", "спящий"), ("сырой", "варёный"),
    ("свежий", "несвежий"), ("спелый", "неспелый"),
    ("доступный", "недоступный"),
    ("тёплый", "прохладный"), ("высокий", "низкий"),
    ("длинный", "короткий"),
    ("следующий", "предыдущий"), ("ранний", "поздний"),
    ("дедушка", "бабушка"), ("дядя", "тётя"),
    ("wach", "schlafend"), ("anwesend", "abwesend"),
    ("sichtbar", "unsichtbar"), ("bekannt", "unbekannt"),
    ("schuldig", "unschuldig"),
    ("vorübergehend", "dauerhaft"), ("roh", "gekocht"),
    ("frisch", "alt"), ("reif", "unreif"),
    ("sauber", "schmutzig"), ("frei", "beschäftigt"),
    ("scharf", "stumpf"), ("weich", "hart"),
    ("warm", "kühl"), ("lang", "kurz"),
    ("breit", "schmal"), ("schwer", "leicht"),
    ("einfach", "schwierig"),
    ("bester", "schlechtester"),
    ("nächster", "vorheriger"), ("früh", "spät"),
    ("oft", "selten"), ("innen", "außen"),
    ("mutter", "vater"), ("sohn", "tochter"),
    ("bruder", "schwester"), ("ehemann", "ehefrau"),
    ("großvater", "großmutter"), ("onkel", "tante"),
    ("tief", "flach"), ("dick", "dünn"),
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
    for u in ("raw", "fresh", "sharp", "next",
              "grandfather", "heads", "сырой", "wach",
              "mutter", "lang")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("raw", "fresh", "sharp", "warm", "next",
              "grandfather", "heads", "certain", "сырой",
              "высокий", "дедушка", "wach", "mutter",
              "lang", "oft", "innen")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave14_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave14_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave14_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave14_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave14_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave14_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
