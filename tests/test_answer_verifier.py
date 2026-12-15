"""AS/AQ/AT: minimal evidence verifier + volume/re-ask/memory game.

AS: forged or empty evidence never confirms; a late verdict after
UNKNOWN does not rewrite the shown answer. AQ/AT: 40 documents of
mixed evidence, re-asking gives the same verdict, an invented detail
ends unknown (honest abstention), and verification stays fast.
"""
import asyncio
import statistics
import time

import pytest
from httpx import ASGITransport, AsyncClient

import app as app_module
from core.adaptive_answer import AnswerStatus, VerificationLedger, classify
from core.answer_verifier import extract_claims, verify_against_evidence

EVIDENCE = "Велан живёт в Гамбурге с 2026-12-13, у проекта 450 ответов канона."


def test_supported_exact_claims_confirm_with_snippets():
    status, evidence, correction = verify_against_evidence(
        "Ты в Гамбурге с 2026-12-13, канон — 450 ответов.", EVIDENCE)
    assert status is AnswerStatus.CONFIRMED
    assert correction is None
    assert any("450" in item for item in evidence)


def test_forged_evidence_does_not_confirm():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence("Канон — 999 ответов.", EVIDENCE)


def test_empty_evidence_and_claimless_answer_abstain():
    with pytest.raises(ValueError):
        verify_against_evidence("Канон — 450 ответов.", "  ")
    with pytest.raises(ValueError):
        verify_against_evidence("Кажется, всё хорошо.", EVIDENCE)


def test_quoted_claim_must_appear_verbatim():
    status, _, _ = verify_against_evidence(
        "Ты говорил «рост из малого».", "Позиция: «рост из малого» — его.")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError):
        verify_against_evidence("Ты говорил «всё задано заранее».", EVIDENCE)


def test_list_markers_are_not_claims_and_decimal_comma_normalises():
    assert extract_claims("1. шаг\n2) шаг") == ()
    status, _, _ = verify_against_evidence("Доля 3,14 процента.", "доля 3.14 процента")
    assert status is AnswerStatus.CONFIRMED


def test_number_claim_does_not_match_inside_longer_number():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence("Всего 12 ответов.", "Год 2012, ответов 120.")
    status, _, _ = verify_against_evidence("Всего 12 ответов.", "Ответов: 12.")
    assert status is AnswerStatus.CONFIRMED


def _volume_corpus() -> str:
    docs = []
    for i in range(40):
        docs.append(
            f"Документ {i}: тема {i}, город номер {1000 + i}, "
            f"дата 2026-{(i % 12) + 1:02d}-15, доля {i}.5 процента, "
            f"отвлекающий факт про погоду и культуру народов.")
    docs.append("Ключевой документ: код проекта 777, старт 2026-12-15.")
    return "\n".join(docs)


def test_volume_documents_reask_consistent_invented_detail_unknown():
    corpus = _volume_corpus()
    verdicts = set()
    for _ in range(3):  # переспрос: same question, same verdict
        status, evidence, _ = verify_against_evidence(
            "Код проекта 777, старт 2026-12-15.", corpus)
        verdicts.add((status, evidence))
    assert len(verdicts) == 1
    assert verdicts.pop()[0] is AnswerStatus.CONFIRMED
    # Игра в памяти: detail that was never in the documents.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence("Код проекта 424242, старт 2026-12-15.", corpus)


def test_verification_speed_p95_well_under_two_seconds():
    corpus = _volume_corpus()
    samples = []
    for _ in range(50):
        started = time.perf_counter()
        verify_against_evidence("Код проекта 777, старт 2026-12-15.", corpus)
        samples.append(time.perf_counter() - started)
    p95 = statistics.quantiles(samples, n=20)[18]
    assert p95 < 0.5  # deterministic check: milliseconds, not seconds


@pytest.fixture(autouse=True)
def fresh_ledger(monkeypatch):
    monkeypatch.setattr(app_module, "_answer_ledger",
                        VerificationLedger(ttl_seconds=30.0))
    monkeypatch.delenv("ADAPTIVE_ANSWER_CHAT", raising=False)
    monkeypatch.setenv("FRACTAL_API_TOKEN", "expected-token")


async def _poll_until(client, answer_id, wanted, tries=50):
    headers = {"Authorization": "Bearer expected-token"}
    body = {}
    for _ in range(tries):
        response = await client.get(f"/answer/{answer_id}", headers=headers)
        assert response.status_code == 200
        body = response.json()
        if body["status"] == wanted:
            return body
        await asyncio.sleep(0.01)
    return body


@pytest.mark.asyncio
async def test_chat_wiring_confirmed_only_with_real_evidence():
    env = app_module._adaptive_envelope(
        "сколько ответов в каноне?", "В каноне 450 ответов.",
        evidence_text=EVIDENCE)
    assert env.status.value == "provisional"
    transport = ASGITransport(app=app_module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = await _poll_until(client, env.answer_id, "confirmed")
    assert body["status"] == "confirmed"
    assert any("450" in item for item in body["evidence"])


@pytest.mark.asyncio
async def test_chat_wiring_unsupported_claim_ends_unknown_not_confirmed():
    env = app_module._adaptive_envelope(
        "сколько ответов в каноне?", "В каноне 999 ответов.",
        evidence_text=EVIDENCE)
    transport = ASGITransport(app=app_module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = await _poll_until(client, env.answer_id, "unknown")
    assert body["status"] == "unknown"
    assert body["evidence"] == []


def test_late_verdict_after_unknown_does_not_rewrite_shown_answer():
    ledger = VerificationLedger(ttl_seconds=0.01)
    env = ledger.submit("В каноне 450 ответов.",
                        classify("сколько ответов в каноне?"))
    ledger.sweep_timeouts(now=env.created_at + 10)
    assert ledger.get(env.answer_id).status is AnswerStatus.UNKNOWN
    with pytest.raises(ValueError):
        ledger.complete(env.answer_id, version=env.version,
                        verdict=AnswerStatus.CONFIRMED,
                        evidence=("450 ← канон",))
    assert ledger.get(env.answer_id).status is AnswerStatus.UNKNOWN


def test_sign_percent_and_compound_claims_are_not_split():
    # A sign/percent/fraction/range/time is part of the claim: components
    # scattered in evidence must never confirm the whole.
    for answer, evidence in [
        ("Температура -5 градусов.", "Температура 5 градусов."),
        ("Температура −5 градусов.", "Температура 5 градусов."),
        ("Рост 12.", "Рост 12%."),
        ("Доля 1/2.", "В комнате 1 стол и 2 стула."),
        ("Диапазон 10-20.", "Есть 10 и отдельно 20."),
        ("Время 12:30.", "Есть 12 и 30."),
        ("Дата 15.12.2026.", "Встреча 15, потом 12, потом 2026."),
        ("Всего 12 ответов.", "Диапазон 10-12 ответов."),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    # The same claims confirm when the evidence states them whole.
    for answer, evidence in [
        ("Температура -5 градусов.", "Температура −5 градусов."),
        ("Скидка 12 %.", "Скидка 12%."),
        ("Доля 1/2.", "Доля 1/2 от целого."),
        ("Диапазон 10–20.", "Диапазон 10-20."),
        ("Время 12:30.", "Время начала 12:30."),
        ("Дата 15.12.2026.", "Дата встречи 15.12.2026."),
    ]:
        status, _, _ = verify_against_evidence(answer, evidence)
        assert status is AnswerStatus.CONFIRMED, answer


def test_verification_many_claims_large_evidence_stays_fast():
    evidence = "\n".join(
        f"- строка памяти номер {i} с текстом про графы и память"
        for i in range(400))
    answer = " ".join(f"номер {350 + i}" for i in range(50))
    started = time.perf_counter()
    status, snippets, _ = verify_against_evidence(answer, evidence)
    elapsed = time.perf_counter() - started
    assert status is AnswerStatus.CONFIRMED
    assert len(snippets) == 50
    assert elapsed < 0.1  # was ~0.39 s re-normalising evidence per claim


def test_coincidental_number_in_other_context_does_not_confirm():
    # The number exists in evidence but states a different fact: an
    # anchor word from the answer clause must match near the evidence
    # number, in the same clause. Abstention (UNKNOWN), never confirm.
    for answer, evidence in [
        ("В каноне 450 ответов.",
         "В библиотеке 450 книг, канон обсуждали вчера."),
        ("Старт проекта 2026-12-15.",
         "Дата рождения друга 2026-12-15, проект обсуждали."),
        ("Температура -5 градусов.",
         "Скидка -5 процентов, температура неизвестна."),
        ("Скидка 12%.", "Влажность 12%, скидка неизвестна."),
        ("В каноне 450 ответов.", "Канон: 450 книг."),
        ("450", "В библиотеке 450 книг."),
        # One supported occurrence must not carry an invented second.
        ("В каноне 450 ответов и 450 книг.", "Канон: ответов 450."),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    # Same facts with matching context still confirm, morphology aside.
    for answer, evidence in [
        ("В каноне 450 ответов.", "Ответов канона: 450."),
        ("Скидка 12%.", "Скидка 12% сегодня."),
        ("Начало в 12:30.", "Начало в 12:30."),
    ]:
        status, _, _ = verify_against_evidence(answer, evidence)
        assert status is AnswerStatus.CONFIRMED, answer


def test_qualifier_around_number_must_match_both_ways():
    # Negation, hypothesis, plan, possibility, bound, scale and an
    # outdated marker state a different fact than the bare number,
    # whichever side carries them; a question states nothing.
    for answer, evidence in [
        ("В каноне 450 ответов.", "В каноне не 450 ответов, а 260."),
        ("Скидка 12%.", "Скидки 12% нет, скидка отменена."),
        ("В каноне 450 ответов.",
         "Если бы в каноне было 450 ответов, было бы хорошо."),
        ("В каноне 450 ответов.", "Планируется довести канон до 450 ответов."),
        ("В каноне 450 ответов.", "Возможно, в каноне 450 ответов."),
        ("В каноне больше 450 ответов.", "В каноне 450 ответов."),
        ("В каноне 450 ответов.", "В каноне больше 450 ответов."),
        ("В каноне больше 450 ответов.", "В каноне меньше 450 ответов."),
        ("В каноне до 450 ответов.", "В каноне 450 ответов."),
        ("В каноне 450 ответов.", "В каноне 450 тысяч ответов."),
        ("В каноне 450 тысяч ответов.", "В каноне 450 ответов."),
        ("В каноне 450 ответов.",
         "Раньше в каноне было 450 ответов. Теперь в каноне 520 ответов."),
        ("В каноне 450 ответов.", "В каноне 450 ответов?"),
        ("В каноне 450 ответов?", "В каноне 450 ответов."),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    # The same qualifier stated on both sides confirms honestly.
    for answer, evidence in [
        ("В каноне не 450 ответов.", "В каноне не 450 ответов, а 260."),
        ("В каноне больше 450 ответов.", "Ответов канона больше 450."),
        ("В каноне 450 тысяч ответов.", "Ответов канона 450 тысяч."),
        ("Планируется довести канон до 450 ответов.",
         "Планируется: канон до 450 ответов."),
    ]:
        status, _, _ = verify_against_evidence(answer, evidence)
        assert status is AnswerStatus.CONFIRMED, answer


def test_invented_name_beside_true_number_does_not_confirm():
    # One supported number must not carry an invented city or person.
    for answer, evidence in [
        ("Велан живёт в Берлине, в каноне 450 ответов.",
         "Велан живёт в Гамбурге, в каноне 450 ответов."),
        ("Проект ведёт Кариф, код проекта 777.",
         "Проект ведёт Велан, код проекта 777."),
        ("Велан говорил «рост из малого».",
         "Велан не говорил «рост из малого», это чужая фраза."),
    ]:
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    status, _, _ = verify_against_evidence(
        "Велан живёт в Гамбурге, в каноне 450 ответов.",
        "Велан живёт в Гамбурге, в каноне 450 ответов.")
    assert status is AnswerStatus.CONFIRMED
