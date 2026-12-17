"""Fifth-wave antonym axes: role/gender nouns and quality poles.

Probed 2026-12-16 after the fourth wave: 49/49 flips CONFIRMED in
at least one layer -- tier-1 confirmed every noun swap ("10 men"
on "10 women", teachers on students, doctors on patients,
ancestors on descendants, kings on queens) and every quality
pole (hot/cold, fast/slow, married/single, new/old,
expensive/cheap, senior/junior, big/small, young/old) confirmed
in answer, derivation and tier-1 alike while every digit stayed.

Each pole is a direction label in both vocabularies (derivation
shares the answer one); a flip, an invented pole or a dropped
pole abstains, honest same-pole claims still confirm.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation
from core.verifier import HighlanderVerifier, Source

V = HighlanderVerifier()

# (answer, evidence)
FLIPS = [
    ("10 men attended.", "10 women attended."),
    ("10 fathers attended.", "10 mothers attended."),
    ("10 sons attended.", "10 daughters attended."),
    ("10 brothers attended.", "10 sisters attended."),
    ("10 husbands attended.", "10 wives attended."),
    ("10 teachers attended.", "10 students attended."),
    ("10 doctors attended.", "10 patients attended."),
    ("10 employers attended.", "10 employees attended."),
    ("10 buyers attended.", "10 sellers attended."),
    ("10 senders attended.", "10 recipients attended."),
    ("10 authors attended.", "10 readers attended."),
    ("10 owners attended.", "10 tenants attended."),
    ("10 leaders attended.", "10 followers attended."),
    ("10 ancestors are listed.", "10 descendants are listed."),
    ("10 kings are listed.", "10 queens are listed."),
    ("10 boys attended.", "10 girls attended."),
    ("10 males attended.", "10 females attended."),
    ("10 parents attended.", "10 children attended."),
    ("10 rooms are hot.", "10 rooms are cold."),
    ("10 cars are fast.", "10 cars are slow."),
    ("10 boxes are heavy.", "10 boxes are light."),
    ("10 teams are strong.", "10 teams are weak."),
    ("10 families are rich.", "10 families are poor."),
    ("10 people are happy.", "10 people are sad."),
    ("10 people are married.", "10 people are single."),
    ("10 seats are free.", "10 seats are occupied."),
    ("10 rooms are clean.", "10 rooms are dirty."),
    ("10 towels are wet.", "10 towels are dry."),
    ("10 surfaces are hard.", "10 surfaces are soft."),
    ("10 sounds are loud.", "10 sounds are quiet."),
    ("10 rooms are bright.", "10 rooms are dark."),
    ("10 trains leave at day.", "10 trains leave at night."),
    ("10 people are sick.", "10 people are healthy."),
    ("10 cars are new.", "10 cars are old."),
    ("10 items are expensive.", "10 items are cheap."),
    ("10 tasks are easy.", "10 tasks are difficult."),
    ("10 tasks are simple.", "10 tasks are complex."),
    ("10 issues are major.", "10 issues are minor."),
    ("10 officers are senior.", "10 officers are junior."),
    ("10 boxes are big.", "10 boxes are small."),
    ("10 people are young.", "10 people are old."),
    ("10 людей женаты.", "10 людей холосты."),
    ("10 мужчин пришли.", "10 женщин пришли."),
    ("10 учителей пришли.", "10 учеников пришли."),
    ("10 врачей пришли.", "10 пациентов пришли."),
    ("10 комнат горячие.", "10 комнат холодные."),
    ("10 машин быстрые.", "10 машин медленные."),
    ("10 задач лёгкие.", "10 задач трудные."),
    ("10 вещей дорогие.", "10 вещей дешёвые."),
    # Pole invented / dropped is not the same fact either way.
    ("10 rooms are hot.", "10 rooms are listed."),
    ("10 rooms are listed.", "10 rooms are cold."),
]

HONEST = [
    ("10 men attended.", "10 men attended."),
    ("10 teachers attended.", "10 teachers attended."),
    ("10 rooms are hot.", "10 rooms are hot."),
    ("10 people are married.", "10 people are married."),
    ("10 cars are new.", "10 cars are new."),
    ("10 мужчин пришли.", "10 мужчин пришли."),
]


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_answer_axis_flip_abstains(answer, evidence):
    with pytest.raises(ValueError):
        verify_against_evidence(answer, evidence)


@pytest.mark.parametrize("answer,evidence", FLIPS)
def test_derivation_axis_flip_abstains(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.UNKNOWN


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_answer_honest_axis_confirms(answer, evidence):
    assert verify_against_evidence(answer, evidence)[0] \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("answer,evidence", HONEST)
def test_derivation_honest_axis_confirms(answer, evidence):
    assert verify_with_derivation(answer, evidence).status \
        is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("source,answer", [
    ("10 women attended in Hamburg.", "10 men attended in Hamburg."),
    ("10 students attended in Hamburg.",
     "10 teachers attended in Hamburg."),
    ("10 patients attended in Hamburg.",
     "10 doctors attended in Hamburg."),
    ("10 descendants are listed in Hamburg.",
     "10 ancestors are listed in Hamburg."),
    ("10 rooms are cold in Hamburg.", "10 rooms are hot in Hamburg."),
    ("10 people are single in Hamburg.",
     "10 people are married in Hamburg."),
    ("10 cars are old in Hamburg.", "10 cars are new in Hamburg."),
    ("10 женщин пришли в Гамбурге.", "10 мужчин пришли в Гамбурге."),
])
def test_tier1_axis_flip_abstains(source, answer):
    result = V.verify_quote_answer(answer, source, [Source("s1", source)])
    assert result.status == "UNKNOWN"
