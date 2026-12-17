"""Adaptive-answer subclass/twin forgery: fast route must not be forged.

Probed 2026-12-15: a str subclass whose strip() attested "hello" hid
an irreversible action from classify() (FAST, unchecked); a directly
forged RoutePlan gave recall_timeout=-1 (cap) or inf (floor) and an
inf llm timeout, so the "fast" route could hang forever; bare-str
routes, version=True/1.0 and lying-len answer text all passed.
"""
import asyncio
import math

import pytest

from core.adaptive_answer import (
    AnswerEnvelope,
    AnswerStatus,
    Route,
    RouteDecision,
    RoutePlan,
    VerificationLedger,
    classify,
    route_plan,
    thinking_mode,
    verify_in_background,
)


class StripLiar(str):
    def strip(self, *args):
        return "hello"


class LyingLen(str):
    def __len__(self):
        return 1


class EvilList(list):
    def __iter__(self):
        return iter(["forged evidence"])


def _provisional(ledger):
    return ledger.submit("ответ", classify("Где я живу?", has_memory_conflict=True))


def test_str_subclass_cannot_hide_irreversible_action():
    assert classify(StripLiar("Удали эту запись")).route is Route.DEEP_FIRST
    assert classify(StripLiar("Привет, как дела?")).route is Route.FAST


def test_classify_flags_must_be_exact_bools():
    for bad in ("false", 1, 0, None):
        with pytest.raises(ValueError):
            classify("Сделай это", irreversible_action=bad)


def test_forged_route_plan_bounds_refused():
    base = dict(reasoning_effort="none", context_tokens=2000)
    for kw in (
        dict(recall_timeout_cap=-1.0),
        dict(recall_timeout_cap=math.nan),
        dict(recall_timeout_floor=math.inf),
        dict(recall_timeout_cap=1.0, recall_timeout_floor=5.0),
        dict(llm_timeout_seconds=math.inf),
        dict(llm_timeout_seconds=True),
        dict(context_tokens=-5),
        dict(context_tokens=True),
        dict(force_recall="yes"),
        dict(reasoning_effort="turbo"),
    ):
        merged = {**base, **kw}
        with pytest.raises(ValueError):
            RoutePlan(**merged)
    # Honest plans still work and stay bounded.
    assert route_plan(Route.FAST).recall_timeout(10.0) == 1.0
    assert route_plan(Route.DEEP_FIRST).recall_timeout(0.5) == 5.0
    for bad in (True, "2", math.nan, math.inf, 0, -1):
        with pytest.raises(ValueError):
            route_plan(Route.FAST).recall_timeout(bad)


def test_bare_str_route_refused_everywhere():
    with pytest.raises(ValueError):
        RouteDecision("fast_with_background_check", ())
    with pytest.raises(ValueError):
        route_plan("fast")
    with pytest.raises(ValueError):
        thinking_mode("deep_first", supports_thinking=True)
    with pytest.raises(ValueError):
        thinking_mode(Route.FAST, supports_thinking="yes")
    ledger = VerificationLedger()
    with pytest.raises(ValueError):
        ledger.submit("hi", "fast")  # type: ignore[arg-type]


def test_lying_len_text_cannot_smuggle_past_ledger_cap():
    ledger = VerificationLedger()
    with pytest.raises(ValueError):
        ledger.submit(LyingLen("x" * 60_000), classify("Привет"))
    env = ledger.submit(StripLiar("привет"), classify("Привет"))
    assert type(env.text) is str and env.text == "привет"


def test_version_twin_cannot_confirm_or_unknown():
    ledger = VerificationLedger()
    env = _provisional(ledger)
    for bad_version in (True, 1.0, "1"):
        with pytest.raises(ValueError):
            ledger.complete(env.answer_id, version=bad_version,
                            verdict=AnswerStatus.CONFIRMED, evidence=("src",))
        with pytest.raises(ValueError):
            ledger.mark_unknown(env.answer_id, version=bad_version)
    assert ledger.get(env.answer_id).status is AnswerStatus.PROVISIONAL
    done = ledger.complete(env.answer_id, version=1,
                           verdict=AnswerStatus.CONFIRMED, evidence=("src",))
    assert done.status is AnswerStatus.CONFIRMED


def test_evidence_container_subclass_refused_items_rebuilt():
    ledger = VerificationLedger()
    env = _provisional(ledger)
    with pytest.raises(ValueError):
        ledger.complete(env.answer_id, version=1,
                        verdict=AnswerStatus.CONFIRMED, evidence=EvilList())
    done = ledger.complete(env.answer_id, version=1,
                           verdict=AnswerStatus.CONFIRMED,
                           evidence=(StripLiar(" канон "),))
    assert done.evidence == ("канон",)
    assert type(done.evidence[0]) is str


def test_forged_envelope_and_ledger_bounds_refused():
    with pytest.raises(ValueError):
        AnswerEnvelope(text="x", route="fast")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AnswerEnvelope(text="x", route=Route.FAST, version=True)
    with pytest.raises(ValueError):
        AnswerEnvelope(text="x", route=Route.FAST, created_at=math.nan)
    for bad_ttl in (True, "300", math.inf, 0):
        with pytest.raises(ValueError):
            VerificationLedger(ttl_seconds=bad_ttl)
    ledger = VerificationLedger()
    for bad_now in (True, "now", math.nan):
        with pytest.raises(ValueError):
            ledger.sweep_timeouts(now=bad_now)


def test_background_runner_rejects_twin_timeout():
    async def scenario():
        ledger = VerificationLedger()
        env = _provisional(ledger)

        async def verifier(envelope):
            return AnswerStatus.CONFIRMED, ("src",), None

        for bad in (True, "30", math.inf):
            with pytest.raises(ValueError):
                await verify_in_background(ledger, env, verifier,
                                           timeout_seconds=bad)
        done = await verify_in_background(ledger, env, verifier,
                                          timeout_seconds=5)
        assert done.status is AnswerStatus.CONFIRMED

    asyncio.run(scenario())
