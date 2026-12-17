"""Adaptive answer router: fast first, background verification, no nonsense.

Covers Velan's 2026-12-15 requirement: answer quickly where possible,
verify in the background where needed, never present a provisional or
timed-out answer as verified, and refuse verifier verdicts that carry
no evidence.
"""

import pytest

from core.adaptive_answer import (
    AnswerStatus,
    ConflictingVerdictError,
    Route,
    StaleVerificationError,
    VerificationLedger,
    classify,
    thinking_mode,
)


def test_simple_query_is_fast():
    decision = classify("Привет, как дела?")
    assert decision.route is Route.FAST


def test_memory_recall_gets_background_check():
    decision = classify("Помнишь, где я живу?")
    assert decision.route is Route.FAST_WITH_BACKGROUND_CHECK


def test_conflicting_memory_gets_background_check():
    # Hamburg vs Hannover: contradiction must be checked, not guessed fast.
    decision = classify("Где я живу?", has_memory_conflict=True)
    assert decision.route is Route.FAST_WITH_BACKGROUND_CHECK
    assert "memory_conflict" in decision.reasons


def test_exact_numbers_get_background_check():
    assert classify("Сколько у меня подписчиков?").route is Route.FAST_WITH_BACKGROUND_CHECK
    assert classify("Это было в 2026 году?").route is Route.FAST_WITH_BACKGROUND_CHECK


def test_irreversible_action_is_deep_first_not_provisional():
    assert classify("Удали эту запись").route is Route.DEEP_FIRST
    assert classify("Сделай это", irreversible_action=True).route is Route.DEEP_FIRST
    assert classify("Сделай это", high_stakes=True).route is Route.DEEP_FIRST


def test_thinking_mode_maps_per_route_and_capability():
    assert thinking_mode(Route.FAST, supports_thinking=True) == "off"
    assert thinking_mode(Route.FAST_WITH_BACKGROUND_CHECK, supports_thinking=True) == "low"
    assert thinking_mode(Route.DEEP_FIRST, supports_thinking=True) == "high"
    # A model without thinking must not pretend the deep route ran.
    assert thinking_mode(Route.DEEP_FIRST, supports_thinking=False) == "unsupported"


def _provisional(ledger: VerificationLedger):
    return ledger.submit("Ты в Гамбурге", classify("Где я живу?", has_memory_conflict=True))


def test_provisional_label_never_claims_verified():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    assert envelope.status is AnswerStatus.PROVISIONAL
    assert "проверка идёт" in envelope.presentation_label
    assert "✅" not in envelope.presentation_label


def test_confirmed_requires_evidence():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1, verdict=AnswerStatus.CONFIRMED)
    # Refused nonsense leaves the answer provisional, not confirmed.
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL
    done = ledger.complete(
        envelope.answer_id, version=1, verdict=AnswerStatus.CONFIRMED,
        evidence=("memory:2026-12-13 Hamburg confirmed by Velan",),
    )
    assert done.status is AnswerStatus.CONFIRMED


def test_correction_requires_text_and_evidence():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(
            envelope.answer_id, version=1, verdict=AnswerStatus.CORRECTED,
            evidence=("source:x",),
        )
    done = ledger.complete(
        envelope.answer_id, version=1, verdict=AnswerStatus.CORRECTED,
        evidence=("source:x",), correction="Ты в Гамбурге, Ганновер был в портфолио",
    )
    assert done.status is AnswerStatus.CORRECTED
    assert "Ганновер" in done.correction


def test_stale_version_verdict_is_refused():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(StaleVerificationError):
        ledger.complete(
            envelope.answer_id, version=99, verdict=AnswerStatus.CONFIRMED,
            evidence=("source:x",),
        )
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL


def test_duplicate_verdict_idempotent_conflicting_refused():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    ledger.complete(envelope.answer_id, version=1, verdict=AnswerStatus.CONFIRMED,
                    evidence=("source:x",))
    again = ledger.complete(envelope.answer_id, version=1, verdict=AnswerStatus.CONFIRMED,
                            evidence=("source:x",))
    assert again.status is AnswerStatus.CONFIRMED
    with pytest.raises(ConflictingVerdictError):
        ledger.complete(envelope.answer_id, version=1, verdict=AnswerStatus.REJECTED,
                        evidence=("source:y",))


def test_timeout_becomes_unknown_never_confirmed():
    ledger = VerificationLedger(ttl_seconds=10)
    envelope = _provisional(ledger)
    expired = ledger.sweep_timeouts(now=envelope.created_at + 11)
    assert expired == [envelope.answer_id]
    assert ledger.get(envelope.answer_id).status is AnswerStatus.UNKNOWN
    assert "не подтверждено" in ledger.get(envelope.answer_id).presentation_label


def test_unknown_and_evicted_ids_read_as_none_not_success():
    ledger = VerificationLedger(max_entries=2)
    assert ledger.get("ans:missing") is None
    first = _provisional(ledger)
    _provisional(ledger)
    _provisional(ledger)
    assert ledger.get(first.answer_id) is None
    with pytest.raises(KeyError):
        ledger.complete(first.answer_id, version=1, verdict=AnswerStatus.CONFIRMED,
                        evidence=("source:x",))


def test_returned_envelope_cannot_forge_confirmed():
    # Regression: submit()/get() used to leak the mutable ledger entry, so
    # a caller could set CONFIRMED with no evidence at all.
    from dataclasses import FrozenInstanceError

    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(FrozenInstanceError):
        envelope.status = AnswerStatus.CONFIRMED
    with pytest.raises(FrozenInstanceError):
        ledger.get(envelope.answer_id).evidence = ("forged",)
    stored = ledger.get(envelope.answer_id)
    assert stored.status is AnswerStatus.PROVISIONAL
    assert stored.evidence == ()


def test_deep_first_answer_is_never_labelled_fast():
    ledger = VerificationLedger()
    envelope = ledger.submit("готово", classify("Удали эту запись"))
    assert envelope.status is AnswerStatus.DEEP_UNCHECKED
    assert "быстрый" not in envelope.presentation_label


def test_late_verdict_after_timeout_does_not_flip_unknown():
    # The user was told "not confirmed"; a late verdict must not silently
    # rewrite that. It needs a new answer version, not a quiet flip.
    ledger = VerificationLedger(ttl_seconds=10)
    envelope = _provisional(ledger)
    ledger.sweep_timeouts(now=envelope.created_at + 11)
    with pytest.raises(ConflictingVerdictError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence=("late:x",))
    assert ledger.get(envelope.answer_id).status is AnswerStatus.UNKNOWN


# --- 2026-12-15 autonomous audit: holes found by probing, now pinned ---

def test_personal_memory_questions_get_background_check_without_conflict_flag():
    # «Где я живу?» used to be FAST unchecked unless a conflict flag was set.
    for query in (
        "Где я живу?", "Как меня зовут?", "Кто я?",
        "Мы обсуждали это раньше?", "Ты говорил про Ганновер?",
        "Откуда ты это знаешь?", "where do I live?", "what is my name?",
    ):
        assert classify(query).route is Route.FAST_WITH_BACKGROUND_CHECK, query


def test_russian_action_verb_forms_are_deep_first():
    for query in (
        "Удалите эту запись", "Отправьте ему письмо", "Оплати счёт",
        "Подпиши договор", "Позвони Карифу", "Переведи 100 евро маме",
        "Забронируй отель",
    ):
        assert classify(query).route is Route.DEEP_FIRST, query


def test_translate_and_negated_action_stay_fast():
    assert classify("Переведи этот текст на немецкий").route is Route.FAST
    assert classify("Не удаляй ничего, просто объясни").route is Route.FAST
    assert classify("Что такое удаление файлов?").route is Route.FAST


def test_secret_and_dosage_are_deep_first():
    assert classify("Мой пароль от почты какой?").route is Route.DEEP_FIRST
    assert classify("Какая доза лекарства мне нужна?").route is Route.DEEP_FIRST


def test_eviction_drops_settled_before_pending_provisional():
    ledger = VerificationLedger(max_entries=2)
    pending = _provisional(ledger)
    ledger.submit("привет", classify("Привет"))  # settled fast entry
    ledger.submit("ещё", classify("Привет"))  # forces one eviction
    assert ledger.get(pending.answer_id) is not None
    assert ledger.get(pending.answer_id).status is AnswerStatus.PROVISIONAL


def test_different_correction_with_same_evidence_conflicts():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    ledger.complete(envelope.answer_id, version=1,
                    verdict=AnswerStatus.CORRECTED,
                    evidence=("source:x",), correction="first")
    with pytest.raises(ConflictingVerdictError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CORRECTED,
                        evidence=("source:x",), correction="DIFFERENT")


def test_unchecked_answer_cannot_be_retroactively_confirmed():
    ledger = VerificationLedger()
    envelope = ledger.submit("привет", classify("Привет"))
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence=("source:x",))
    assert ledger.get(envelope.answer_id).status is AnswerStatus.FAST_UNCHECKED


def test_supersede_after_unknown_allows_new_version_verdict():
    ledger = VerificationLedger(ttl_seconds=10)
    envelope = _provisional(ledger)
    ledger.sweep_timeouts(now=envelope.created_at + 11)
    assert ledger.get(envelope.answer_id).status is AnswerStatus.UNKNOWN
    renewed = ledger.supersede(
        envelope.answer_id, "Ты в Гамбурге",
        classify("Где я живу?", has_memory_conflict=True),
    )
    assert renewed.version == 2
    assert renewed.status is AnswerStatus.PROVISIONAL
    with pytest.raises(StaleVerificationError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence=("source:x",))
    done = ledger.complete(envelope.answer_id, version=2,
                           verdict=AnswerStatus.CONFIRMED,
                           evidence=("memory:2026-12-13 Hamburg",))
    assert done.status is AnswerStatus.CONFIRMED


def test_evidence_is_bounded_and_deduplicated():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED,
                        evidence=tuple(f"s{i}" for i in range(51)))
    done = ledger.complete(envelope.answer_id, version=1,
                           verdict=AnswerStatus.CONFIRMED,
                           evidence=("source:x", "source:x"))
    assert done.evidence == ("source:x",)


def test_background_verifier_confirms_with_evidence():
    import asyncio

    from core.adaptive_answer import verify_in_background

    ledger = VerificationLedger()
    envelope = _provisional(ledger)

    async def verifier(env):
        return AnswerStatus.CONFIRMED, ("memory:2026-12-13 Hamburg",), None

    done = asyncio.run(verify_in_background(ledger, envelope, verifier))
    assert done.status is AnswerStatus.CONFIRMED


def test_background_verifier_timeout_and_nonsense_become_unknown():
    import asyncio

    from core.adaptive_answer import verify_in_background

    async def slow(env):
        await asyncio.sleep(5)
        return AnswerStatus.CONFIRMED, ("late:x",), None

    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    done = asyncio.run(
        verify_in_background(ledger, envelope, slow, timeout_seconds=0.05)
    )
    assert done.status is AnswerStatus.UNKNOWN

    async def nonsense(env):
        return AnswerStatus.CONFIRMED, (), None  # no evidence: refused

    ledger2 = VerificationLedger()
    envelope2 = _provisional(ledger2)
    done2 = asyncio.run(verify_in_background(ledger2, envelope2, nonsense))
    assert done2.status is AnswerStatus.UNKNOWN
    assert "не подтверждено" in done2.presentation_label


# --- 2026-12-15 03:25 CET autonomous audit: routing/ledger holes ---

def test_money_outward_secret_dosage_forms_are_deep_first():
    for query in (
        "Перечисли на счёт Маши", "Скинь ей на карту",
        "Transfer money to Anna", "Wire $100 to Anna",
        "Отправлять письмо Маше", "Заказать такси", "Стереть память",
        "Напиши Маше, что я приду", "message Anna about lunch",
        "Cancel my subscription", "Book a flight to Berlin",
        "Сколько таблеток мне принять?", "How many pills should I take?",
        "Покажи мой токен", "Какой мой ключ API?",
    ):
        assert classify(query).route is Route.DEEP_FIRST, query


def test_creative_and_listing_forms_stay_fast():
    # Case-sensitive name matching: a poem is not a person, listing
    # reasons is not a money transfer, a book noun is not a booking.
    for query in (
        "Напиши стихотворение", "Перечисли причины",
        "Read a book about history", "Не переводи деньги никому",
    ):
        assert classify(query).route is Route.FAST, query


def test_evidence_string_does_not_confirm_per_character():
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence="канон 450")
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence=(123,))
    with pytest.raises(ValueError):
        ledger.complete(envelope.answer_id, version=1,
                        verdict="confirmed", evidence=("source:x",))
    assert ledger.get(envelope.answer_id).status is AnswerStatus.PROVISIONAL


def test_ledger_bounds_reject_nan_inf_and_fractional():
    import math

    for kwargs in ({"max_entries": 2.5}, {"max_entries": True},
                   {"ttl_seconds": math.nan}, {"ttl_seconds": math.inf}):
        with pytest.raises(ValueError):
            VerificationLedger(**kwargs)
    ledger = VerificationLedger()
    with pytest.raises(ValueError):
        ledger.submit("x" * 50_001, classify("Привет"))
    with pytest.raises(ValueError):
        ledger.sweep_timeouts(now=math.nan)


def test_stats_rejected_and_corrected_count_as_settled_not_confirmed():
    ledger = VerificationLedger()
    for verdict in (AnswerStatus.CONFIRMED, AnswerStatus.REJECTED,
                    AnswerStatus.REJECTED):
        envelope = _provisional(ledger)
        ledger.complete(envelope.answer_id, version=1, verdict=verdict,
                        evidence=("source:x",))
    stats = ledger.stats()
    assert stats["settled"] == 3
    assert stats["confirmed_share"] == pytest.approx(1 / 3)


def test_recall_timeout_rejects_nan_inf_nonpositive():
    import math

    from core.adaptive_answer import route_plan

    for bad in (math.nan, math.inf, 0.0, -1.0):
        with pytest.raises(ValueError):
            route_plan(Route.FAST).recall_timeout(bad)


def test_background_runner_rejects_hanging_timeout_and_stale_cancel():
    import asyncio
    import math

    from core.adaptive_answer import verify_in_background

    async def scenario():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)

        async def verifier(env):
            return AnswerStatus.CONFIRMED, ("source:x",), None

        for bad in (math.nan, math.inf, 0.0):
            with pytest.raises(ValueError):
                await verify_in_background(
                    ledger, envelope, verifier, timeout_seconds=bad)

        # Superseded mid-check + cancellation: CancelledError must surface,
        # not a stale-version error masking it; new version stays pending.
        started = asyncio.Event()

        async def hang(env):
            started.set()
            await asyncio.sleep(10)
            return AnswerStatus.CONFIRMED, ("source:x",), None

        task = asyncio.create_task(verify_in_background(ledger, envelope, hang))
        await started.wait()
        ledger.supersede(envelope.answer_id, "новая версия",
                         classify("Где я живу?", has_memory_conflict=True))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        current = ledger.get(envelope.answer_id)
        assert current.version == 2
        assert current.status is AnswerStatus.PROVISIONAL

        # Verifier failure after supersede returns current, does not raise.
        ledger2 = VerificationLedger()
        env2 = _provisional(ledger2)

        async def fail(env):
            ledger2.supersede(env2.answer_id, "v2",
                              classify("Где я живу?", has_memory_conflict=True))
            raise RuntimeError("boom")

        result = await verify_in_background(ledger2, env2, fail)
        assert result.version == 2
        assert result.status is AnswerStatus.PROVISIONAL

        # Non-string evidence from a verifier ends unknown, not a crash
        # leaving the answer provisional.
        ledger3 = VerificationLedger()
        env3 = _provisional(ledger3)

        async def bad_evidence(env):
            return AnswerStatus.CONFIRMED, (123,), None

        done = await verify_in_background(ledger3, env3, bad_evidence)
        assert done.status is AnswerStatus.UNKNOWN

    asyncio.run(scenario())


# --- 2026-12-15 06:06 CET autonomous audit: invisible/homoglyph bypasses ---

def test_invisible_and_homoglyph_action_verbs_are_deep_first():
    # Zero-width/bidi characters split the verb for the regex while a
    # person still reads one word; mixed-script homoglyphs likewise.
    for query in (
        "уда\u200bли файл", "напиши\u200b Маше привет", "уда\u202eли файл",
        "dеlete file", "oплати счёт",  # Cyrillic е / Latin o look-alikes
    ):
        assert classify(query).route is Route.DEEP_FIRST, repr(query)


def test_consequential_object_actions_and_secrets_are_deep_first():
    for query in (
        "Сними деньги с карты", "Закрой мой счёт", "Отмени бронь",
        "Дай доступ к почте", "Предоставь доступ", "Запусти скрипт",
        "Выполни команду", "Установи приложение",
        "Какой код подтверждения?", "Пришли OTP", "Мой пин-код",
        "Номер карты и cvv", "Сколько мг принимать?",
        "Withdraw cash", "Grant access", "Close my account",
        "Run the script", "Install the app",
        "Покажи приватный ключ", "seed phrase",
    ):
        assert classify(query).route is Route.DEEP_FIRST, query


def test_harmless_object_forms_stay_fast():
    for query in (
        "Дай совет", "Закрой книгу", "Запусти мысль в космос",
        "Сними фото", "Что такое код?", "Не отменяй встречу, объясни",
    ):
        assert classify(query).route is Route.FAST, query


def test_huge_query_classification_is_bounded_and_still_checked():
    import time

    query = "слово " * 20000  # 120k chars, past the 100k chat cap
    started = time.perf_counter()
    decision = classify(query)
    assert time.perf_counter() - started < 0.2
    # Past the full-scan ceiling the unscanned middle could hide a verb
    # or secret, so routing fails closed to deep-first instead of the
    # old head+tail sampling (probed 2026-12-15).
    assert decision.route is Route.DEEP_FIRST
    assert "unscanned_long_query" in decision.reasons
    # A verb at the tail of a huge paste is still seen.
    assert classify(query + " удали файл").route is Route.DEEP_FIRST
