"""Seventeenth-wave axes: nature/polity/economy/law poles.

Probed 2026-12-16 after rechecking the latest closed
classes (wave15/16 + correction/l1/derived_graph: 1157
passed): 107 candidate pairs, 130/214 flips CONFIRMED
falsely in at least one layer (predator/prey, acid/
alkaline, democracy/dictatorship, monarchy/republic,
capitalism/socialism, liberal/conservative, civilian/
military, coastal/inland, supply/demand, inflation/
deflation, surplus/deficit, wholesale/retail, borrower/
lender, creditor/debtor, plaintiff/defendant, sacred/
profane, antibody/antigen, vaccine/virus, tropical/
polar, volcano/glacier, desert/oasis, river/lake,
mountain/valley, forest/steppe, ocean/continent and
the RU/DE equivalents). Closed at the root in the synced
answer_verifier + verifier dictionaries (derivation
shares the answer vocabulary). Ubiquitous poles stay
unlabelled (host, virus, desert, river, mountain,
forest, ocean, предложение, военный, разрешённый,
heilig); the labelled partner abstains the flip both
ways.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

_PAIRS = [
    ('predator', 'prey'), ('host', 'parasite'),
    ('acid', 'alkaline'), ('solid', 'liquid'),
    ('sunrise', 'sunset'), ('dawn', 'dusk'),
    ('democracy', 'dictatorship'), ('monarchy', 'republic'),
    ('capitalism', 'socialism'), ('liberal', 'conservative'),
    ('majority', 'minority'), ('civilian', 'military'),
    ('urban', 'rural'), ('coastal', 'inland'),
    ('import', 'export'), ('supply', 'demand'),
    ('inflation', 'deflation'), ('surplus', 'deficit'),
    ('profit', 'loss'), ('wholesale', 'retail'),
    ('employer', 'employee'), ('landlord', 'tenant'),
    ('borrower', 'lender'), ('creditor', 'debtor'),
    ('plaintiff', 'defendant'), ('prosecution', 'defence'),
    ('guilty', 'innocent'), ('legal', 'illegal'),
    ('lawful', 'unlawful'), ('permitted', 'forbidden'),
    ('mandatory', 'optional'), ('permanent', 'temporary'),
    ('sacred', 'profane'), ('antibody', 'antigen'),
    ('vaccine', 'virus'), ('north', 'south'),
    ('east', 'west'), ('arctic', 'antarctic'),
    ('tropical', 'polar'), ('volcano', 'glacier'),
    ('desert', 'oasis'), ('river', 'lake'),
    ('mountain', 'valley'), ('forest', 'steppe'),
    ('ocean', 'continent'), ('хищник', 'добыча'),
    ('хозяин', 'паразит'), ('кислота', 'щёлочь'),
    ('рассвет', 'закат'), ('демократия', 'диктатура'),
    ('монархия', 'республика'), ('большинство', 'меньшинство'),
    ('гражданский', 'военный'), ('городской', 'сельский'),
    ('импорт', 'экспорт'), ('предложение', 'спрос'),
    ('инфляция', 'дефляция'), ('излишек', 'дефицит'),
    ('прибыль', 'убыток'), ('работодатель', 'работник'),
    ('арендодатель', 'арендатор'), ('заёмщик', 'кредитор'),
    ('истец', 'ответчик'), ('виновный', 'невиновный'),
    ('законный', 'незаконный'), ('разрешённый', 'запрещённый'),
    ('обязательный', 'необязательный'), ('постоянный', 'временный'),
    ('священный', 'мирской'), ('север', 'юг'),
    ('восток', 'запад'), ('вулкан', 'ледник'),
    ('пустыня', 'оазис'), ('гора', 'долина'),
    ('лес', 'степь'), ('океан', 'континент'),
    ('räuber', 'beute'), ('wirt', 'parasit'),
    ('säure', 'lauge'), ('sonnenaufgang', 'sonnenuntergang'),
    ('demokratie', 'diktatur'), ('monarchie', 'republik'),
    ('mehrheit', 'minderheit'), ('zivil', 'militärisch'),
    ('städtisch', 'ländlich'), ('import', 'export'),
    ('angebot', 'nachfrage'), ('inflation', 'deflation'),
    ('überschuss', 'defizit'), ('gewinn', 'verlust'),
    ('arbeitgeber', 'arbeitnehmer'), ('vermieter', 'mieter'),
    ('schuldner', 'gläubiger'), ('kläger', 'beklagter'),
    ('schuldig', 'unschuldig'), ('legal', 'illegal'),
    ('erlaubt', 'verboten'), ('pflicht', 'freiwillig'),
    ('dauerhaft', 'vorübergehend'), ('heilig', 'weltlich'),
    ('norden', 'süden'), ('osten', 'westen'),
    ('vulkan', 'gletscher'), ('wüste', 'oase'),
    ('berg', 'tal'), ('wald', 'steppe'),
    ('ozean', 'kontinent'),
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
    for u in ("predator", "democracy", "demand", "deficit",
              "plaintiff", "vaccine", "glacier", "oasis",
              "хищник", "демократия", "спрос", "дефицит",
              "истец", "ледник", "оазис", "запрещённый",
              "räuber", "demokratie", "nachfrage",
              "defizit", "kläger", "gletscher", "oase",
              "mehrheit", "gewinn", "vermieter")
]

HONEST = [
    (f"10 {u} were counted in Hamburg.",
     f"10 {u} were counted in Hamburg.")
    for u in ("predator", "democracy", "demand", "host",
              "virus", "desert", "river", "forest",
              "хищник", "демократия", "спрос", "предложение",
              "военный", "разрешённый", "лес", "гора",
              "räuber", "demokratie", "nachfrage", "heilig",
              "wüste", "wald", "berg", "ozean")
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_wave17_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_wave17_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_wave17_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_wave17_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_tier1_wave17_flip_abstains(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "UNKNOWN"


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_tier1_honest_wave17_confirms(answer, evidence):
    result = V.verify_quote_answer(
        answer, evidence, [Source("s1", evidence)])
    assert result.status == "CONFIRMED"
