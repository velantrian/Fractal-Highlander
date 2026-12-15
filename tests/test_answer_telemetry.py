"""AV: confirmed/unknown telemetry without answer text (2026-12-15).

The confirmed share is measured over settled checks only and is None
until something settles — an empty ledger is neither 0% nor 100%.
"""
import pytest
from httpx import ASGITransport, AsyncClient

import app as app_module
from core.adaptive_answer import AnswerStatus, VerificationLedger, classify

PROVISIONAL_Q = "сколько ответов в каноне?"


def _settled_ledger() -> VerificationLedger:
    ledger = VerificationLedger(ttl_seconds=30.0)
    decision = classify(PROVISIONAL_Q)
    confirmed = ledger.submit("В каноне 450 ответов.", decision)
    ledger.complete(confirmed.answer_id, version=confirmed.version,
                    verdict=AnswerStatus.CONFIRMED,
                    evidence=("450 ← канон",))
    unknown = ledger.submit("В каноне 999 ответов.", decision)
    ledger.mark_unknown(unknown.answer_id, version=unknown.version)
    ledger.submit("Ещё проверяется.", decision)  # stays provisional
    return ledger


def test_stats_counts_and_share_over_settled_only():
    stats = _settled_ledger().stats()
    assert stats["counts"]["confirmed"] == 1
    assert stats["counts"]["unknown"] == 1
    assert stats["counts"]["provisional"] == 1
    assert stats["settled"] == 2
    assert stats["confirmed_share"] == 0.5


def test_stats_empty_ledger_share_is_none_not_zero_or_hundred():
    stats = VerificationLedger().stats()
    assert stats["settled"] == 0
    assert stats["confirmed_share"] is None
    assert all(count == 0 for count in stats["counts"].values())


def test_stats_carry_no_answer_text():
    stats = _settled_ledger().stats()
    assert "450" not in repr(stats)
    assert "каноне" not in repr(stats)


@pytest.mark.asyncio
async def test_answer_stats_endpoint_requires_token_and_reports(monkeypatch):
    monkeypatch.setattr(app_module, "_answer_ledger", _settled_ledger())
    monkeypatch.setenv("FRACTAL_API_TOKEN", "expected-token")
    transport = ASGITransport(app=app_module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        denied = await client.get("/answer-stats")
        assert denied.status_code in (401, 403)
        ok = await client.get(
            "/answer-stats",
            headers={"Authorization": "Bearer expected-token"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["ledger"]["confirmed_share"] == 0.5
    assert body["ledger"]["settled"] == 2
    assert "adaptive_errors" in body
