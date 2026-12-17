"""Scope qualifiers must not drop out of an extractive answer (2026-12-17).

Dropping "some/all/most/few", "except/unless", "only" or a frequency
pole widens the claim, but the direction/comparator vanish checks only
fired when every such token vanished -- a surviving "after"/"patients"
pole masked the dropped qualifier and the widened extract CONFIRMED
(11/13 probed). Exception/condition words had no critical token at
all, and RU "в большинстве случаев" missed the majority pole.
Scope qualifiers now match exactly (dropped or invented abstains).
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def verdict(source, answer):
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)])


WIDENED = [
    ("Some patients improved after the treatment.",
     "Patients improved after the treatment."),
    ("All patients improved after the treatment.",
     "Patients improved after the treatment."),
    ("Most patients improved after treatment.",
     "Patients improved after treatment."),
    ("Few patients improved after treatment.",
     "Patients improved after treatment."),
    ("The drug works after meals except in children.",
     "The drug works after meals."),
    ("The drug works after meals unless the dose is doubled.",
     "The drug works after meals."),
    ("Access is allowed after login only for admins.",
     "Access is allowed after login."),
    ("The cache sometimes works after restart.",
     "The cache works after restart."),
    ("Некоторые пациенты выздоровели после лечения.",
     "Пациенты выздоровели после лечения."),
    ("Все пациенты выздоровели после лечения.",
     "Пациенты выздоровели после лечения."),
    ("Система работает в большинстве случаев после перезапуска.",
     "Система работает после перезапуска."),
    ("Препарат работает после еды кроме детей.",
     "Препарат работает после еды."),
    ("Кэш иногда работает после перезапуска.",
     "Кэш работает после перезапуска."),
    # Invented qualifier narrows to a claim the source never made.
    ("Patients improved after the treatment.",
     "Some patients improved after the treatment."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_scope_qualifier_drop_abstains(source, answer):
    res = verdict(source, answer)
    assert res.status == "UNKNOWN"
    assert res.verified_source_ids == ()


KEPT = [
    ("Some patients improved after the treatment.",
     "Some patients improved after the treatment."),
    ("The drug works after meals except in children.",
     "The drug works after meals except in children."),
    ("Система работает в большинстве случаев после перезапуска.",
     "Система работает в большинстве случаев после перезапуска."),
    ("Paris is the capital city of France.",
     "Paris is the capital of France."),
]


@pytest.mark.parametrize("source,answer", KEPT)
def test_scope_qualifier_kept_still_confirms(source, answer):
    res = verdict(source, answer)
    assert res.status == "CONFIRMED"
    assert res.verified_source_ids == ("s1",)
