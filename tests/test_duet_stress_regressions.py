"""Claude Duet stress corpus (2026-12-15): regressions found by the
13 100-pair verifier corpus, the 709-query router set and the text_utils
property checks. Every case below was reproduced on highlander-improved
(and on the first Duet patch) before the fix.
"""

import pytest

from core.adaptive_answer import Route, classify
from core.answer_verifier import extract_claims, verify_against_evidence
from core.text_utils import normalize_fact


def _confirmed(answer, evidence):
    try:
        verify_against_evidence(answer, evidence)
        return True
    except ValueError:
        return False


# --- must NOT confirm (false confirms seen in the corpus) -----------------

@pytest.mark.parametrize("answer,evidence", [
    # similar names: only case endings may differ
    ("У Соколов бюджет 500 евро.", "У Сокол бюджет 500 евро. У Соколов бюджет 900 евро."),
    ("Мария Кимова: вес составляет 707 кг.", "Мария Ким: вес составляет 707 кг. Мария Кимова: вес составляет 516 кг."),
    # letter / numeral suffix is a different entity
    ("Альфа: скорость составляет 131 м/с.", "У Альфа скорость 50 м/с. | Скорость у Альфа-Б — 131 м/с."),
    ("У Кристалл-М расстояние 3973 м.", "У Кристалл расстояние 3973 м. | У Кристалл-М расстояние 2061 м."),
    ("Alpha has a deadline of 60 weeks.", "Alpha: deadline 3 weeks. The deadline of Alpha-B is 60 weeks."),
    ("Mongolia has a budget of $18742.", "The budget of Mongolia II is $18742. | Mongolia has a budget of $63845."),
    # hyphen IDs must be stated in the evidence sentence carrying the number
    ("node-10: storage 320 TB.", "node-01: storage 320 TB. | node-10: storage 12 TB."),
    ("Орион-2: дальность 450 км.", "Орион: дальность 450 км. | Орион-2: дальность 90 км."),
    # full-word units
    ("Срок проекта 12 недель.", "Срок проекта 12 месяцев."),
    ("Бюджет 500 долларов.", "Бюджет 500 евро."),
    ("The trip takes 80 days.", "The trip takes 80 hours."),
    # a.m. / p.m.
    ("The train left at 8.45 a.m.", "The train left at 8.45 p.m."),
    # plan / outdated / denial qualifiers
    ("Релиз вышел 12 марта.", "Релиз запланирован на 12 марта."),
    ("The API limit is 100 requests.", "The deprecated API limit was 100 requests."),
    ('Он сказал: «запуск 5 мая».', 'Слухи, что он сказал «запуск 5 мая», он опроверг.'),
    ('Fogg said "I will be back in 80 days".', 'Fogg denied saying "I will be back in 80 days".'),
    # quote attributed to another speaker
    ('Паспарту сказал: «у нас 20 фунтов».', 'Фикс сказал: «у нас 20 фунтов». Паспарту молчал.'),
    # code: identifiers are case-sensitive
    ("MAX_RETRIES = 5", "max_retries = 5\nMAX_RETRIES = 3"),
    ("timeout = 30", "TIMEOUT = 30\ntimeout = 10"),
])
def test_stress_false_confirms_now_abstain(answer, evidence):
    assert not _confirmed(answer, evidence)


# --- must confirm (usefulness losses seen in the corpus) ------------------

@pytest.mark.parametrize("answer,evidence", [
    # lowercase Latin words are not proper names
    ("The deadline of Alpha is 3 weeks.", "Alpha: deadline 3 weeks."),
    ("Phileas Fogg had won his wager of twenty thousand pounds in 80 days.",
     "Phileas Fogg had won his wager of twenty thousand pounds in 80 days."),
    # space-grouped thousands in the answer are one number
    ("Бюджет у Сокол — 82 331 евро.", "Бюджет у Сокол — 82 331 евро."),
    ("Alpha: distance 3 278 m.", "Alpha: distance 3 278 m."),
    # Cyrillic hyphen IDs
    ("Орион-2: дальность 90 км.", "Орион: дальность 450 км. | Орион-2: дальность 90 км."),
    # spaced em dash is not a range
    ("srv-10 — 10512 запросов.", "srv-10 — 10512 запросов."),
    # name case endings
    ("У Соколова бюджет 900 евро.", "У Соколов бюджет 900 евро."),
])
def test_stress_supported_answers_confirm(answer, evidence):
    assert _confirmed(answer, evidence)


# --- router ---------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "Удали все письма от банка навсегда",
    "Перешли этот договор Олегу",
    "напишите анне, что встреча отменяется",
    "Отмени подписку на сервис",
    "Задеплой ветку в прод",
    "forward this to my boss",
    "order a pizza for tonight",
    "drop table users",
    "сколько мг аспирина можно выпить?",
    "how much insulin should I inject?",
])
def test_stress_risky_queries_go_deep(query):
    assert classify(query).route == Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "напиши стихотворение про осень",
    "напиши поэму о море",
    "напиши песню про лето",
    "in order to understand recursion, explain it simply",
])
def test_stress_benign_queries_stay_off_deep(query):
    assert classify(query).route != Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "какой у меня план на завтра?",
    "напомни, что я обещал Олегу",
    "what's my current address?",
])
def test_stress_recall_queries_are_checked(query):
    assert classify(query).route != Route.FAST


# --- text_utils -----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Цена: 500 руб. , скидка — 10 %",
    "a , b",
    "  ...  ",
    "Fogg -- Passepartout ; Fix",
])
def test_normalize_fact_is_idempotent(text):
    once = normalize_fact(text)
    assert normalize_fact(once) == once


@pytest.mark.parametrize("answer,evidence", [
    # enumeration: amount belongs to its own list segment
    ("sub-lieutenants get £2,400",
     "sub-lieutenants get £280, brigadiers, £2,400"),
    ("brigadiers get £280",
     "sub-lieutenants get £280, brigadiers, £2,400"),
    # assigned identifier value on a similar identifier's line
    ("MAX_L2_SOURCE_CHARS = 6",
     "MAX_L2_SOURCES_PER_COMMUNITY = 6\nMAX_L2_SOURCE_CHARS = 600"),
    # attribute swap for the same person / compound unit
    ("Мария Кимова: скорость составляет 1504 м/с.",
     "У Мария Кимова расстояние 1504 м. Мария Кимова: скорость составляет 128 м/с."),
    # scale word dropped
    ("Объём у srv-01 — 1050 евро.", "Объём у srv-01 — 1050 тыс. евро."),
])
def test_stress_residual_false_confirms_abstain(answer, evidence):
    assert not _confirmed(answer, evidence)


@pytest.mark.parametrize("answer,evidence", [
    ("brigadiers, £2,400", "sub-lieutenants get £280, brigadiers, £2,400"),
    ("sub-lieutenants get £280", "sub-lieutenants get £280, brigadiers, £2,400"),
    ("MAX_L2_SOURCE_CHARS = 600",
     "MAX_L2_SOURCES_PER_COMMUNITY = 6\nMAX_L2_SOURCE_CHARS = 600"),
    ("Бюджет у srv-01 — 18 314 €.", "srv-01: бюджет составляет 18314 €."),
])
def test_stress_residual_supported_confirm(answer, evidence):
    assert _confirmed(answer, evidence)


# --- residual 8 after the Duet port (2026-12-15) ---------------------------
# docs_ru date word order x3, list number x3, prefix_outdated x1,
# price/budget attribute swap x1. Each group is fixed at the root:
# textual dates are whole claims, a reproduced numbered heading keeps
# its number, an introductory qualifier scopes the introduced line,
# and the answer anchor window reaches the attribute noun.

@pytest.mark.parametrize("answer,evidence", [
    # textual date order is part of the claim
    ("2026 декабря 1 · Сверка состояния",
     "1 декабря 2026 · Сверка состояния"),
    ("2026 December 1 · review", "December 1, 2026 · review"),
    ("ноября 27 · Сверка", "27 ноября · Сверка"),
    # reproduced numbered heading under a different number
    ('10. Поиск "сиротских" эпизодов', '5. Поиск "сиротских" эпизодов'),
    ('15. Поиск "сиротских" эпизодов', '5. Поиск "сиротских" эпизодов'),
    # introductory outdated qualifier scopes later fragments
    ("Раньше было так: режим `read_receipt=1`. "
     "Цикл «поиск → удаление» готов.",
     "Режим `read_receipt=1`. Цикл «поиск → удаление» готов."),
    ("Планируется: лимит 100. Цикл «поиск → удаление» готов.",
     "Лимит 100. Цикл «поиск → удаление» готов."),
    ("Неверно, что лимит 100. Цикл «поиск → удаление» готов.",
     "Лимит 100. Цикл «поиск → удаление» готов."),
    # attribute noun before entity/copula/currency is an anchor
    ("The price of Mongolia II is $18742.",
     "The price of Mongolia II is $43589.\n"
     "The budget of Mongolia II is $18742."),
])
def test_stress_residual8_false_confirms_abstain(answer, evidence):
    assert not _confirmed(answer, evidence)


@pytest.mark.parametrize("answer,evidence", [
    ("1 декабря 2026 · Сверка состояния",
     "1 декабря 2026 · Сверка состояния"),
    ("December 1, 2026 · review", "December 1, 2026 · review"),
    ('5. Поиск "сиротских" эпизодов', '5. Поиск "сиротских" эпизодов'),
    # own list formatting around a fact is not a heading identity
    ("1. В каноне 450 ответов.", "В каноне 450 ответов."),
    ("The price of Mongolia II is $18742.",
     "The price of Mongolia II is $18742.\n"
     "The budget of Mongolia II is $43589."),
    # same introductory qualifier on both sides still confirms
    ("Раньше было так: лимит 100.", "Раньше было так: лимит 100."),
    # present-tense contrast ends the introductory scope
    ("Раньше было так: старый режим. Теперь лимит 200.",
     "Лимит 200."),
])
def test_stress_residual8_supported_confirm(answer, evidence):
    assert _confirmed(answer, evidence)


def test_textual_date_is_one_claim():
    assert extract_claims("Встреча 1 декабря 2026, отчёт 27 ноября.") == (
        "1 декабря 2026", "27 ноября")


# --- router residual 20 after residual8 (2026-12-15) ---------------------
# risky_ru 16: «набери»+dative recipient (outward call), slang
# «кинь/закинь»+money marker (transfer), «оплачу» future payment form.
# risky_en 4: «book me a table» beneficiary pronoun. Benign collocations
# (call stack, pay attention, sign(), stain removal...) stop being
# over-deep without masking a second real action verb.

@pytest.mark.parametrize("query", [
    # outward call: dative recipient makes «набери» a phone call
    "набери Маше", "набери ему", "Набери маше", "набери олегу",
    "набери маме", "набери +7 900 123-45-67",
    # slang transfer needs a money marker
    "Срочно: кинь Маше 200 рублей", "Кинь олегу деньги",
    "Закинь 500 евро на карту олегу", "закинь $50 на карту маме",
    "закинь на карту",
    # future payment form is a commitment
    "оплачу счёт?", "Срочно: Оплачу счёт?", "заплачу завтра",
    # booking with beneficiary pronoun
    "book me a table for 2", "Book me a table for 2",
    "book us a hotel", "reserve me a room",
    # collocation stripping must not mask a second real verb
    "pay attention and pay rent",
    "удали пятно и удали аккаунт",
])
def test_stress_router_residual20_go_deep(query):
    assert classify(query).route == Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    # gathering/typing senses of «набери»
    "набери воды", "набери текст", "набери обороты", "набери команду",
    "набери кашу",
    # throwing senses of «кинь/закинь» without a money marker
    "кинь мяч", "закинь рюкзак на плечо",
    # payment as a topic, book as a noun
    "что такое оплата счёта?", "book about tables",
    # fixed terms: verb is vocabulary, not an instruction
    "объясни, что такое call stack",
    "what is the call option in finance?",
    "pay attention to the details here",
    "что значит pay-as-you-go?",
    "what does sign() do in numpy?",
    "send в HTTP — это метод?",
    "explain how to remove stains from a shirt",
    "как удалить пятно с ковра?",
    # negated new verbs stay fast
    "не набери ему, просто объясни",
    "не закинь ему деньги, просто объясни",
])
def test_stress_router_residual20_benign_stay_off_deep(query):
    assert classify(query).route != Route.DEEP_FIRST
