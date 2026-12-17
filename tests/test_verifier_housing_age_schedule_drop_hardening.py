"""Housing/education/age/schedule/intake qualifier drops abstain.

Regression (probe 2026-12-17, HOLES=13/20): "course is
accredited, rent 900 warm/cold, flat is furnished, children
under 12, adults over 65, valid on weekdays, take with food"
and RU equivalents all CONFIRMED the widened bare claim,
masked by surviving "after/после". Fixed at the root in
core/verifier.py: scope:accreditation/housing_terms/
age_limit/schedule_days/intake_context poles, and
dir:warm/cold/weekday/weekend/below/above joined the
exact-scope set in _scope. Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ('The course is accredited after March.',
     'The course is after March.'),
    ('Rent is 900 euros warm after March.',
     'Rent is 900 euros after March.'),
    ('Rent is 900 euros cold after March.',
     'Rent is 900 euros after March.'),
    ('The flat is furnished after March.',
     'The flat is after March.'),
    ('Children under 12 travel free after March.',
     'Children travel free after March.'),
    ('Adults over 65 pay half after March.',
     'Adults pay half after March.'),
    ('The ticket is valid on weekdays after March.',
     'The ticket is valid after March.'),
    ('Take 5 mg with food after March.',
     'Take 5 mg after March.'),
    ('Курс аккредитован после марта.',
     'Курс после марта.'),
    ('Аренда 900 евро с отоплением после марта.',
     'Аренда 900 евро после марта.'),
    ('Дети до 12 лет едут бесплатно после марта.',
     'Дети едут бесплатно после марта.'),
    ('Билет действует по будням после марта.',
     'Билет действует после марта.'),
    ('Принимать 5 мг во время еды после марта.',
     'Принимать 5 мг после марта.'),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_qualifier_drop_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_exact_kept_text_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
