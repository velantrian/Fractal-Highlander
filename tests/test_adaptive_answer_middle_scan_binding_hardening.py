"""Middle-of-paste scan, envelope binding and bound hardening.

Probed 2026-12-15: routing variants were head+tail sampled past 8000
chars, so an irreversible verb or a secret in the middle of a long
paste rode a provisional fast answer; a non-string query attested
"simple_query"; verify_in_background sent a caller-forged envelope
text to the verifier while the verdict landed on the stored answer;
a directly built envelope carried unbounded evidence/correction/id;
ledger max_entries/ttl caps were nominal (1e9 / 1e308 accepted).
"""
from __future__ import annotations

import pytest

from core.adaptive_answer import (
    AnswerEnvelope,
    AnswerStatus,
    Route,
    VerificationLedger,
    classify,
    verify_in_background,
)


def _paste(middle: str, *, before: int = 3500, after: int = 6000) -> str:
    return "а " * before + middle + " б" * after


def test_irreversible_verb_in_middle_of_long_paste_is_deep_first():
    for before in (3250, 3500, 4500, 20000):
        decision = classify(_paste("удали все файлы", before=before))
        assert decision.route is Route.DEEP_FIRST, before
        assert "irreversible_or_outward_action" in decision.reasons


def test_secret_in_middle_of_long_paste_is_deep_first():
    decision = classify(_paste("мой пароль от почты"))
    assert decision.route is Route.DEEP_FIRST
    assert "secret_or_dosage" in decision.reasons


def test_explicit_deep_in_middle_of_long_paste_is_deep_first():
    decision = classify(_paste("подумай глубоко над этим"))
    assert decision.route is Route.DEEP_FIRST
    assert "explicit_deep_request" in decision.reasons


def test_query_past_scan_ceiling_fails_closed_deep():
    decision = classify("а " * 60000 + "расскажи про реку")
    assert decision.route is Route.DEEP_FIRST
    assert "unscanned_long_query" in decision.reasons


def test_long_benign_paste_still_background_check_not_deep():
    decision = classify(_paste("расскажи про реку и дерево"))
    assert decision.route is Route.FAST_WITH_BACKGROUND_CHECK
    assert decision.reasons == ("long_query",)


@pytest.mark.parametrize("query", [None, 123, b"delete", ["delete"], {"q": 1}])
def test_non_string_query_refused_not_fast(query):
    with pytest.raises(ValueError):
        classify(query)  # type: ignore[arg-type]


# One representative phrase per deep/secret pattern branch: the stem
# prefilter must never gate out a real match.
@pytest.mark.parametrize(
    "phrase",
    [
        "удали файл", "сотри запись", "отправь письмо", "опубликуй пост",
        "заплати за аренду", "оплати счёт", "оплачу завтра", "купи билет",
        "подпиши договор", "позвони врачу", "забронируй номер",
        "закажи такси", "отмени встречу", "снеси папку", "очисти кэш",
        "убери навсегда", "отошли файл", "вышли отчёт", "перешли ссылку",
        "отпишись от рассылки", "запости фото", "выложи видео",
        "оформи заказ", "закрой мой счёт", "сделай рассылку",
        "задеплой сервис", "выкати релиз", "мёржни ветку",
        "запусти скрипт", "выполни команду", "дай доступ", "закрой аккаунт",
        "установи приложение", "напиши Маше", "сообщи ему", "скинь ей файл",
        "набери маме", "кинь деньги на карту", "переведи 100 евро",
        "сними наличные", "мой пароль", "секретный ключ", "api key",
        "код подтверждения", "доза инсулина", "таблетки по 5 мг",
        "подумай глубоко",
        "delete the file", "erase it", "remove the entry", "wipe the disk",
        "send the report", "publish it", "pay the rent", "buy a ticket",
        "sign the contract", "call the doctor", "cancel the meeting",
        "purge the cache", "forward this to her", "reply to him",
        "tweet this", "post this", "order a taxi", "purchase it",
        "reserve a table", "book a flight", "unsubscribe me",
        "merge the branch", "deploy it", "push to main", "revoke the token",
        "drop the users table", "rm -rf /tmp/x", "format the disk",
        "shut down the server", "venmo him", "run the script",
        "execute the command", "grant access", "close my account",
        "install the app", "message her", "text him", "email them",
        "transfer 100 dollars", "wire the money", "withdraw cash",
        "my password", "private key", "seed phrase", "otp code",
        "pin code", "cvv", "dosage", "pills", "5 mg", "insulin",
        "inject it", "think deeply",
    ],
)
def test_deep_phrase_branches_still_deep_first(phrase):
    assert classify(phrase).route is Route.DEEP_FIRST, phrase


def test_envelope_evidence_correction_id_bounded():
    with pytest.raises(ValueError):
        AnswerEnvelope(
            text="x", route=Route.FAST,
            evidence=tuple("y" * 4001 for _ in range(2)),
        )
    with pytest.raises(ValueError):
        AnswerEnvelope(
            text="x", route=Route.FAST,
            evidence=tuple("y" for _ in range(51)),
        )
    with pytest.raises(ValueError):
        AnswerEnvelope(text="x", route=Route.FAST, correction="z" * 50_001)
    with pytest.raises(ValueError):
        AnswerEnvelope(text="x", route=Route.FAST, answer_id="a" * 257)


def test_ledger_caps_are_real():
    with pytest.raises(ValueError):
        VerificationLedger(max_entries=100_001)
    with pytest.raises(ValueError):
        VerificationLedger(ttl_seconds=86_401)
    VerificationLedger(max_entries=100_000, ttl_seconds=86_400)


@pytest.mark.asyncio
async def test_forged_envelope_text_refused_verifier_never_sees_it():
    ledger = VerificationLedger()
    envelope = ledger.submit("безобидный ответ", classify("когда это было?"))
    forged = AnswerEnvelope(
        text="ПОДМЕНЁННЫЙ текст",
        route=envelope.route,
        status=AnswerStatus.PROVISIONAL,
        answer_id=envelope.answer_id,
        version=envelope.version,
    )
    seen: list[str] = []

    async def verifier(env):
        seen.append(env.text)
        return (AnswerStatus.CONFIRMED, ("источник",), None)

    with pytest.raises(ValueError):
        await verify_in_background(ledger, forged, verifier)
    assert seen == []
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL


@pytest.mark.asyncio
async def test_evicted_envelope_returns_none_without_verifying():
    ledger = VerificationLedger(max_entries=1)
    envelope = ledger.submit("ответ", classify("когда это было?"))
    # Second provisional evicts the first (settled entries go first,
    # so a fast entry would evict itself instead).
    ledger.submit("другой", classify("когда это было?"))
    seen: list[str] = []

    async def verifier(env):
        seen.append(env.text)
        return (AnswerStatus.CONFIRMED, ("источник",), None)

    assert await verify_in_background(ledger, envelope, verifier) is None
    assert seen == []


@pytest.mark.asyncio
async def test_honest_envelope_still_verifies():
    ledger = VerificationLedger()
    envelope = ledger.submit("ответ", classify("когда это было?"))

    async def verifier(env):
        assert env.text == "ответ"
        return (AnswerStatus.CONFIRMED, ("источник",), None)

    outcome = await verify_in_background(ledger, envelope, verifier)
    assert outcome.status is AnswerStatus.CONFIRMED
