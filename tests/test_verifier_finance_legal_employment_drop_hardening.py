"""Finance/legal/offer/employment qualifier drops must abstain.

Regression (probe 2026-12-17, HOLES=40/47): "before fees/taxes,
gross, net of fees, per capita/share, annualized, compounded,
nominal/real terms, excluding VAT, including shipping, tax-/
duty-/interest-/rent-/royalty-/commission-/penalty-free,
guaranteed, insured, in Germany/EU/Canada, while supplies
last, limited time, subject to availability, full-time,
remotely, on probation, seasonal" and RU equivalents all
CONFIRMED the widened bare claim, masked by surviving "after";
"non-refundable/non-toxic" confirmed the flipped adjective.
Fixed at the root in core/verifier.py: scope:finance_basis/
guarantee/offer/employment/geography poles, dir:full/remote/
real joined the exact-scope set, gross re-asserted after the
German dir:big row, and non- joined the negation cues.
Geography is a named list; generic proper-noun drop remains
open judgement. Exact kept text still confirms.
"""
import pytest

from core.verifier import HighlanderVerifier, Source


def _status(source: str, answer: str) -> str:
    return HighlanderVerifier().verify_quote_answer(
        answer, source, [Source("s1", source)]).status


WIDENED = [
    ('The fund returned 10 percent before fees after March.',
     'The fund returned 10 percent after March.'),
    ('The fund returned 10 percent before taxes after March.',
     'The fund returned 10 percent after March.'),
    ('The fund returned 10 percent gross after March.',
     'The fund returned 10 percent after March.'),
    ('The fund returned 10 percent net of fees after March.',
     'The fund returned 10 percent after March.'),
    ('The fund returned 10 percent inflation-adjusted after March.',
     'The fund returned 10 percent after March.'),
    ('Income rose 10 percent per capita after March.',
     'Income rose 10 percent after March.'),
    ('Earnings rose 10 percent per share after March.',
     'Earnings rose 10 percent after March.'),
    ('The yield was 10 percent annualized after March.',
     'The yield was 10 percent after March.'),
    ('The yield was 10 percent compounded after March.',
     'The yield was 10 percent after March.'),
    ('Wages rose 10 percent in nominal terms after March.',
     'Wages rose 10 percent after March.'),
    ('Wages rose 10 percent in real terms after March.',
     'Wages rose 10 percent after March.'),
    ('The price is 100 euros excluding VAT after March.',
     'The price is 100 euros after March.'),
    ('The price is 100 euros including shipping after March.',
     'The price is 100 euros after March.'),
    ('The deposit is non-refundable after March.',
     'The deposit is refundable after March.'),
    ('The return is guaranteed after March.',
     'The return is after March.'),
    ('Deposits are insured after March.',
     'Deposits are after March.'),
    ('The bond is tax-free after March.',
     'The bond is after March.'),
    ('The goods are duty-free after March.',
     'The goods are after March.'),
    ('The loan is interest-free after March.',
     'The loan is after March.'),
    ('The flat is rent-free after March.',
     'The flat is after March.'),
    ('The music is royalty-free after March.',
     'The music is after March.'),
    ('Trading is commission-free after March.',
     'Trading is after March.'),
    ('Withdrawal is penalty-free after March.',
     'Withdrawal is after March.'),
    ('The service is available in Germany after March.',
     'The service is available after March.'),
    ('The drug is approved in the EU after March.',
     'The drug is approved after March.'),
    ('The product is legal in Canada after March.',
     'The product is legal after March.'),
    ('The offer is for members only after March.',
     'The offer is after March.'),
    ('The offer is for adults only after March.',
     'The offer is after March.'),
    ('The offer lasts while supplies last after March.',
     'The offer lasts after March.'),
    ('The offer is for a limited time after March.',
     'The offer is after March.'),
    ('Seats are subject to availability after March.',
     'Seats are after March.'),
    ('He works part-time after March.',
     'He works after March.'),
    ('He works full-time after March.',
     'He works after March.'),
    ('He works remotely after March.',
     'He works after March.'),
    ('He works on probation after March.',
     'He works after March.'),
    ('The job is temporary after March.',
     'The job is after March.'),
    ('The job is seasonal after March.',
     'The job is after March.'),
    ('Фонд дал 10 процентов до налогов после марта.',
     'Фонд дал 10 процентов после марта.'),
    ('Фонд дал 10 процентов до комиссий после марта.',
     'Фонд дал 10 процентов после марта.'),
    ('Доход вырос на 10 процентов на душу населения после марта.',
     'Доход вырос на 10 процентов после марта.'),
    ('Цена 100 евро без НДС после марта.',
     'Цена 100 евро после марта.'),
    ('Цена 100 евро с доставкой после марта.',
     'Цена 100 евро после марта.'),
    ('Вклад застрахован после марта.',
     'Вклад после марта.'),
    ('Услуга доступна в Германии после марта.',
     'Услуга доступна после марта.'),
    ('Предложение только для взрослых после марта.',
     'Предложение после марта.'),
    ('Он работает удалённо после марта.',
     'Он работает после марта.'),
    ('Он работает на испытательном сроке после марта.',
     'Он работает после марта.'),
    ("Non-refundable tickets sell after March.",
     "Refundable tickets sell after March."),
    ("It is non-toxic after March.", "It is toxic after March."),
    ("The non-profit works after March.",
     "The profit works after March."),
]


@pytest.mark.parametrize("source,answer", WIDENED)
def test_widened_finance_claim_abstains(source, answer):
    assert _status(source, answer) != "CONFIRMED"


@pytest.mark.parametrize("source,answer", WIDENED)
def test_exact_kept_text_still_confirms(source, answer):
    assert _status(source, source) == "CONFIRMED"
