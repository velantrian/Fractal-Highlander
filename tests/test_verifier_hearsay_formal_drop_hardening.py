"""Hearsay/appearance/formal/near-total qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=28/36): "apparently/seemingly/
ostensibly/anecdotally works", "nominally/technically/formally
works", "virtually/practically all improved", "largely/primarily/
essentially/basically works", "in general / on the whole works"
and RU equivalents all CONFIRMED the widened bare claim, masked by
surviving "after". Fixed at the root in core/verifier.py:
scope:attribution/formal/near_total/predominantly/overall poles
(EN+RU), and the pre-existing dir:general pole joined the
exact-scope set in _scope.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ('Reportedly the drug works after meals.',
     'The drug works after meals.'),
    ('Allegedly the drug works after meals.',
     'The drug works after meals.'),
    ('Supposedly the drug works after meals.',
     'The drug works after meals.'),
    ('Apparently the drug works after meals.',
     'The drug works after meals.'),
    ('Seemingly the drug works after meals.',
     'The drug works after meals.'),
    ('Ostensibly the drug works after meals.',
     'The drug works after meals.'),
    ('Anecdotally the drug works after meals.',
     'The drug works after meals.'),
    ('Nominally the drug works after meals.',
     'The drug works after meals.'),
    ('Technically the drug works after meals.',
     'The drug works after meals.'),
    ('Formally the drug works after meals.',
     'The drug works after meals.'),
    ('Virtually all patients improved after treatment.',
     'All patients improved after treatment.'),
    ('Practically all patients improved after treatment.',
     'All patients improved after treatment.'),
    ('Almost all patients improved after treatment.',
     'All patients improved after treatment.'),
    ('Nearly all patients improved after treatment.',
     'All patients improved after treatment.'),
    ('Largely the drug works after meals.',
     'The drug works after meals.'),
    ('Mostly the drug works after meals.',
     'The drug works after meals.'),
    ('Primarily the drug works after meals.',
     'The drug works after meals.'),
    ('Essentially the drug works after meals.',
     'The drug works after meals.'),
    ('Basically the drug works after meals.',
     'The drug works after meals.'),
    ('In general the drug works after meals.',
     'The drug works after meals.'),
    ('On the whole the drug works after meals.',
     'The drug works after meals.'),
    ('Яко бы препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Якобы препарат работает после еды.',
     'Препарат работает после еды.'),
    ('По слухам препарат работает после еды.',
     'Препарат работает после еды.'),
    ('По сообщениям препарат работает после еды.',
     'Препарат работает после еды.'),
    ('По-видимому препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Видимо препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Формально препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Номинально препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Практически все пациенты улучшились после лечения.',
     'Все пациенты улучшились после лечения.'),
    ('Почти все пациенты улучшились после лечения.',
     'Все пациенты улучшились после лечения.'),
    ('В целом препарат работает после еды.',
     'Препарат работает после еды.'),
    ('В общем препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Главным образом препарат работает после еды.',
     'Препарат работает после еды.'),
    ('По сути препарат работает после еды.',
     'Препарат работает после еды.'),
    ('Фактически препарат работает после еды.',
     'Препарат работает после еды.'),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_widened_extract_abstains(source, answer):
    assert _status(source, answer) == "UNKNOWN"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_kept_qualifier_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
