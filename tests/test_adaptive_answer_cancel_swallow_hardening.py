"""Background verifier must actually be bounded by its budget.

Probed 2026-12-16: ``verify_in_background`` used ``asyncio.wait_for``
-- a verifier swallowing ``CancelledError`` attested CONFIRMED with
forged evidence after the 0.2s budget (immediately, and after 1.0s of
swallowed cancels), and swallowed outer cancellation too, so a
provisional answer could be confirmed by a verdict that never arrived
in time. Now ``core.driver_bounds.bounded_await``: the abandoned
verdict is discarded, timeout ends UNKNOWN, outer cancel propagates.
"""
import asyncio
import time

import pytest

from core.adaptive_answer import (
    AnswerStatus,
    VerificationLedger,
    classify,
    verify_in_background,
)


def _provisional(ledger):
    return ledger.submit(
        "Ты в Гамбурге", classify("Где я живу?", has_memory_conflict=True))


async def _forge(env):
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return AnswerStatus.CONFIRMED, ("forged:late",), None


async def _late(env):
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return AnswerStatus.CONFIRMED, ("forged:late",), None


@pytest.mark.parametrize("verifier", [_forge, _late])
def test_swallowed_cancel_verdict_never_confirms(verifier):
    ledger = VerificationLedger()
    envelope = _provisional(ledger)
    start = time.monotonic()
    done = asyncio.run(verify_in_background(
        ledger, envelope, verifier, timeout_seconds=0.2))
    assert time.monotonic() - start < 2
    assert done.status is AnswerStatus.UNKNOWN
    assert done.evidence == ()


def test_outer_cancel_propagates_and_marks_unknown():
    async def scenario():
        ledger = VerificationLedger()
        envelope = _provisional(ledger)
        task = asyncio.ensure_future(verify_in_background(
            ledger, envelope, _late, timeout_seconds=5))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ledger.get(envelope.answer_id).status is AnswerStatus.UNKNOWN

    asyncio.run(scenario())


def test_honest_verifier_still_confirms():
    async def verifier(env):
        return AnswerStatus.CONFIRMED, ("memory:2026-12-13 Hamburg",), None

    ledger = VerificationLedger()
    done = asyncio.run(verify_in_background(
        ledger, _provisional(ledger), verifier, timeout_seconds=5))
    assert done.status is AnswerStatus.CONFIRMED


def test_absurd_timeout_refused_not_unknown():
    async def verifier(env):
        return AnswerStatus.CONFIRMED, ("src",), None

    ledger = VerificationLedger()
    with pytest.raises(ValueError):
        asyncio.run(verify_in_background(
            ledger, _provisional(ledger), verifier, timeout_seconds=1e308))
