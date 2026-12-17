"""Travel/food/tech qualifier drops abstain.

Regression (probe 2026-12-17, HOLES=30/30): "nonstop flight,
checked/carry-on baggage, vegan/gluten-free/organic meal,
works offline, beta version, transferable ticket,
multiple-entry visa, ensuite/shared room, hybrid job,
online/in-person course, rechargeable battery, waterproof
watch, open in winter, frozen fish, fresh bread" and RU
equivalents all CONFIRMED the widened bare claim, masked by
surviving "after/после". Fixed at the root in
core/verifier.py: scope:travel_terms/diet/tech_release
poles, and dir:online/offline/winter/fresh/frozen/multiple/
direct_ru joined the exact-scope set in _scope. Exact kept
text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ('The flight is nonstop after March.',
     'The flight is after March.'),
    ('The fare includes checked baggage after March.',
     'The fare includes baggage after March.'),
    ('The fare includes carry-on baggage after March.',
     'The fare includes baggage after March.'),
    ('The meal is vegan after March.',
     'The meal is after March.'),
    ('The meal is gluten-free after March.',
     'The meal is after March.'),
    ('The food is organic after March.',
     'The food is after March.'),
    ('The app works offline after March.',
     'The app works after March.'),
    ('The version is beta after March.',
     'The version is after March.'),
    ('The ticket is transferable after March.',
     'The ticket is after March.'),
    ('The visa is multiple-entry after March.',
     'The visa is after March.'),
    ('The room is ensuite after March.',
     'The room is after March.'),
    ('The bathroom is shared after March.',
     'The bathroom is after March.'),
    ('The job is hybrid after March.',
     'The job is after March.'),
    ('The course is online after March.',
     'The course is after March.'),
    ('The course is in-person after March.',
     'The course is after March.'),
    ('The battery is rechargeable after March.',
     'The battery is after March.'),
    ('The watch is waterproof after March.',
     'The watch is after March.'),
    ('The resort is open in winter after March.',
     'The resort is open after March.'),
    ('The fish is frozen after March.',
     'The fish is after March.'),
    ('The bread is fresh after March.',
     'The bread is after March.'),
    ('Рейс прямой после марта.', 'Рейс после марта.'),
    ('Блюдо веганское после марта.', 'Блюдо после марта.'),
    ('Приложение работает офлайн после марта.',
     'Приложение работает после марта.'),
    ('Версия бета после марта.', 'Версия после марта.'),
    ('Билет возвратный после марта.', 'Билет после марта.'),
    ('Курс онлайн после марта.', 'Курс после марта.'),
    ('Часы водонепроницаемые после марта.',
     'Часы после марта.'),
    ('Рыба замороженная после марта.', 'Рыба после марта.'),
    ('Работа гибридная после марта.', 'Работа после марта.'),
    ('Виза многократная после марта.', 'Виза после марта.'),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_qualifier_drop_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_exact_kept_text_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
