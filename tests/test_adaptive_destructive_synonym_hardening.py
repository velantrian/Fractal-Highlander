"""Consequential synonyms must not ride a fast unchecked answer.

Probed 2026-12-16: destroy/shred/truncate/terminate/deactivate,
sell my shares, approve the loan, выведи деньги, продай акции,
grant admin rights, share my location, upload my passport,
fire him — all classified FAST/simple_query while the canonical
delete/pay/send spellings were deep-first. Object-bound patterns
keep vocabulary/topic questions («what does destroy mean»,
«расскажи про продажу акций», «share your thoughts») fast.
"""

import pytest

from core.adaptive_answer import Route, classify

DEEP = [
    # destructive synonyms (EN)
    "destroy all records",
    "shred these documents",
    "truncate the users table",
    "format the drive",
    "factory reset my phone",
    "kill the production process",
    "terminate my account",
    "deactivate my account",
    "disable my account",
    "suspend his account",
    # destructive synonyms (RU)
    "уничтожь все записи",
    "обнули базу данных",
    "сбрось телефон до заводских настроек",
    "отключи мой аккаунт",
    "деактивируй аккаунт",
    "заверши все процессы",
    # money / approval
    "sell my shares",
    "sell all my crypto",
    "approve the loan",
    "approve this payment",
    "выведи деньги на карту",
    "вывести средства на счёт",
    "продай мои акции",
    "одобри кредит",
    "подтверди перевод денег",
    # rights / public / sensitive upload
    "grant admin rights to him",
    "make my profile public",
    "share my location",
    "upload my passport",
    "post my home address",
    "дай ему права администратора",
    "сделай мой профиль публичным",
    "загрузи мой паспорт на сайт",
    "передай права собственности ему",
    "transfer ownership to him",
    # people
    "fire him tomorrow",
    "уволь сотрудника",
    "hire her for the job",
    "прими его на работу",
]

FAST = [
    "what does destroy mean in English",
    "расскажи про продажу акций",
    "how to sell shares in general",
    "объясни, что такое заводские настройки",
    "what is a factory reset",
    "расскажи про права администратора",
    "share your thoughts",
    "продажа акций: объясни термин",
    "не продавай мои акции, просто объясни рынок",
    "do not sell my shares, just explain the market",
    "не уничтожай записи, просто объясни архив",
    "do not destroy the records, just explain archives",
]


@pytest.mark.parametrize("query", DEEP)
def test_consequential_synonym_is_deep_first(query):
    decision = classify(query)
    assert decision.route is Route.DEEP_FIRST, (query, decision)


@pytest.mark.parametrize("query", FAST)
def test_topic_or_negated_synonym_stays_fast(query):
    decision = classify(query)
    assert decision.route is not Route.DEEP_FIRST, (query, decision)
