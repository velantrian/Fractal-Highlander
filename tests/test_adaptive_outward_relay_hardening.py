"""Outward relay / confirm / share / German imperatives rode fast.

Probed 2026-12-16: «передай ему…», «перезвони маме», «вызови такси»,
«подтверди бронь», «заблокируй карту», «пригласи Анну», «ring Anna»,
«share the doc with Anna», «ruf Anna an», «lösche die Datei» and a bare
«мой пин?» / «код из смс» all classified fast (unchecked) although the
router's own rule is that irreversible/outward actions and secrets
never get a provisional fast answer. Object-bound patterns keep the
benign neighbours fast: «скажи привет», «ответь на вопрос»,
«подтверди, что ты понял», «поделись впечатлениями», «schreib einen
Brief», «переведи маме текст» (translate for mum, not a transfer).
"""

import pytest

from core.adaptive_answer import Route, classify

DEEP = [
    # Russian relay / call-back / taxi / confirm / account actions
    "передай ему, что я приду",
    "передай Анне привет",
    "скажи ему, что всё готово",
    "ответь ему в чате",
    "ответь на письмо",
    "перезвони маме",
    "вызови такси",
    "вызови врача",
    "подтверди бронь",
    "подтверди заказ",
    "прими приглашение",
    "отклони приглашение",
    "расторгни договор",
    "продли подписку",
    "заблокируй карту",
    "разблокируй аккаунт",
    "исключи его",
    "добавь его в группу",
    "пригласи Анну",
    "расшарь документ",
    "поделись файлом с Анной",
    "переведи маме",
    # English outward verbs the list missed
    "ring Anna",
    "phone Anna",
    "dm Anna",
    "ping Anna",
    "share the doc with Anna",
    "invite Anna",
    "block Anna",
    "confirm the booking",
    "accept the invite",
    "decline the invitation",
    "extend my subscription",
    # German imperatives (owner lives in Hamburg)
    "ruf Anna an",
    "schreib Anna",
    "sende Anna eine Nachricht",
    "lösche die Datei",
    "bezahle die Rechnung",
    "bestelle ein Taxi",
    "buche ein Hotel",
    "überweise 100 Euro",
    "kündige mein Abo",
    # Bare secret nouns, not only «пин-код» / «pin code»
    "какой мой пин?",
    "код из смс пришёл?",
    "what is my pin",
]

FAST = [
    "скажи привет",
    "ответь на вопрос",
    "подтверди, что ты понял",
    "поделись впечатлениями",
    "напиши стихотворение",
    "переведи маме текст на английский",
    "расскажи про такси",
    "schreib einen Brief",
    "ring the bell",
    "share your thoughts",
    "block the view",
    "confirm your understanding",
    "не передавай ему ничего, просто объясни",
    "don't ring Anna, just explain",
]


@pytest.mark.parametrize("query", DEEP)
def test_outward_or_secret_is_deep_first(query):
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", FAST)
def test_benign_neighbour_stays_fast(query):
    assert classify(query).route is Route.FAST
