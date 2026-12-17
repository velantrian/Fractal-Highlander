"""Concurrent duplicate background checks must be single-flight.

Probe 2026-12-17: two verify_in_background calls for the same
(answer_id, version) both ran the verifier; the race winner's
CONFIRMED was recorded and the second verifier's conflicting
REJECTED was silently swallowed. That doubles verifier cost and
makes the recorded verdict a scheduling accident. The duplicate
now waits for the owner's outcome without running a verifier, and
never marks another check's answer unknown.
"""
import asyncio

import pytest

from core.adaptive_answer import (
    AnswerStatus,
    Route,
    RouteDecision,
    VerificationLedger,
    verify_in_background,
)


def _provisional(ledger):
    return ledger.submit(
        "The capital is Paris.",
        RouteDecision(
            route=Route.FAST_WITH_BACKGROUND_CHECK, reasons=("probe",)),
    )


def test_concurrent_duplicate_runs_verifier_once():
    async def run():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)
        calls = 0

        async def verifier(_env):
            nonlocal calls
            calls += 1
            n = calls
            await asyncio.sleep(0.05)
            verdict = (
                AnswerStatus.CONFIRMED if n == 1 else AnswerStatus.REJECTED)
            return verdict, (f"evidence {n}",), None

        results = await asyncio.gather(
            verify_in_background(ledger, envelope, verifier),
            verify_in_background(ledger, envelope, verifier),
        )
        return ledger, envelope, calls, results

    ledger, envelope, calls, results = asyncio.run(run())
    assert calls == 1
    assert [r.status for r in results] == [AnswerStatus.CONFIRMED] * 2
    assert ledger.get(envelope.answer_id).status is AnswerStatus.CONFIRMED
    assert not ledger._inflight  # claim released


def test_duplicate_with_short_timeout_returns_provisional_not_unknown():
    async def run():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)

        async def slow(_env):
            await asyncio.sleep(0.2)
            return AnswerStatus.CONFIRMED, ("evidence",), None

        owner = asyncio.ensure_future(
            verify_in_background(ledger, envelope, slow))
        await asyncio.sleep(0.01)  # owner claims first
        duplicate = await verify_in_background(
            ledger, envelope, slow, timeout_seconds=0.02)
        # Still the owner's check: provisional, not sabotaged to unknown.
        assert duplicate.status is AnswerStatus.PROVISIONAL
        assert ledger.get(envelope.answer_id).status is (
            AnswerStatus.PROVISIONAL)
        return await owner

    assert asyncio.run(run()).status is AnswerStatus.CONFIRMED


def test_cancelled_duplicate_does_not_mark_unknown():
    async def run():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)

        async def slow(_env):
            await asyncio.sleep(0.2)
            return AnswerStatus.CONFIRMED, ("evidence",), None

        owner = asyncio.ensure_future(
            verify_in_background(ledger, envelope, slow))
        await asyncio.sleep(0.01)
        duplicate = asyncio.ensure_future(
            verify_in_background(ledger, envelope, slow))
        await asyncio.sleep(0.01)
        duplicate.cancel()
        with pytest.raises(asyncio.CancelledError):
            await duplicate
        assert ledger.get(envelope.answer_id).status is (
            AnswerStatus.PROVISIONAL)
        return await owner

    assert asyncio.run(run()).status is AnswerStatus.CONFIRMED


def test_owner_failure_releases_claim_for_a_fresh_check():
    async def run():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)

        async def broken(_env):
            raise RuntimeError("verifier down")

        first = await verify_in_background(ledger, envelope, broken)
        assert first.status is AnswerStatus.UNKNOWN
        assert not ledger._inflight
        # A superseded new version can claim and verify normally.
        renewed = ledger.supersede(
            envelope.answer_id, "The capital is Paris, France.",
            RouteDecision(
                route=Route.FAST_WITH_BACKGROUND_CHECK, reasons=("retry",)))

        async def good(_env):
            return AnswerStatus.CONFIRMED, ("evidence",), None

        return await verify_in_background(ledger, renewed, good)

    assert asyncio.run(run()).status is AnswerStatus.CONFIRMED
