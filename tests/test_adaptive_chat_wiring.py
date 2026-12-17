"""AK/AN/AO: adaptive_answer wired into app.py /chat honestly.

Flag off or core failure -> plain reply fields stay None (fallback is not
masked as checked). Provisional -> pollable, expires to unknown, and no
path here can fabricate confirmed.
"""
import time

import pytest
from httpx import ASGITransport, AsyncClient

import app as app_module
from core.adaptive_answer import VerificationLedger


@pytest.fixture(autouse=True)
def fresh_ledger(monkeypatch):
    monkeypatch.setattr(app_module, "_answer_ledger", VerificationLedger(ttl_seconds=0.05))
    monkeypatch.delenv("ADAPTIVE_ANSWER_CHAT", raising=False)


def test_flag_off_returns_none(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_ANSWER_CHAT", "0")
    assert app_module._adaptive_envelope("когда это было?", "ответ") is None


def test_core_failure_falls_back_to_none(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("core down")
    monkeypatch.setattr(app_module, "classify", boom)
    before = app_module._adaptive_errors
    assert app_module._adaptive_envelope("привет", "ответ") is None
    assert app_module._adaptive_errors == before + 1


def test_exact_fact_question_is_provisional_not_confirmed():
    env = app_module._adaptive_envelope("когда я это говорил?", "вчера")
    assert env is not None
    assert env.status.value == "provisional"
    assert "провер" in env.presentation_label


def test_simple_query_is_fast_unchecked():
    env = app_module._adaptive_envelope("привет", "привет!")
    assert env.status.value == "fast_unchecked"
    assert env.route.value == "fast"


def test_irreversible_action_is_deep_first_never_provisional():
    env = app_module._adaptive_envelope("удали это сообщение", "хорошо")
    assert env.route.value == "deep_first"
    assert env.status.value == "deep_unchecked"


@pytest.mark.asyncio
async def test_poll_endpoint_provisional_then_unknown_never_confirmed(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_TOKEN", "expected-token")
    env = app_module._adaptive_envelope("сколько раз я говорил?", "три")
    transport = ASGITransport(app=app_module.app)
    headers = {"Authorization": "Bearer expected-token"}
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.get(f"/answer/{env.answer_id}", headers=headers)
        assert first.status_code == 200
        assert first.json()["status"] == "provisional"
        time.sleep(0.08)
        later = await client.get(f"/answer/{env.answer_id}", headers=headers)
        assert later.json()["status"] == "unknown"
        missing = await client.get("/answer/ans:nope", headers=headers)
        assert missing.status_code == 404
        unauth = await client.get(f"/answer/{env.answer_id}")
        assert unauth.status_code == 401


# --- Route-before-answer: the route changes work, not just the label ---

def test_route_plan_fast_caps_and_deep_earns_label():
    from core.adaptive_answer import Route, route_plan

    fast, deep = route_plan(Route.FAST), route_plan(Route.DEEP_FIRST)
    assert fast.recall_timeout(2.5) == 1.0 and fast.reasoning_effort == "none"
    assert fast.recall_timeout(0.5) == 0.5  # cap never raises a tighter config
    assert deep.recall_timeout(2.5) == 5.0 and deep.reasoning_effort == "high"
    assert deep.force_recall and deep.context_tokens > fast.context_tokens
    bg = route_plan(Route.FAST_WITH_BACKGROUND_CHECK)
    assert bg.recall_timeout(2.5) == 2.5 and bg.reasoning_effort == "low"


def test_decision_reused_without_reclassifying(monkeypatch):
    decision = app_module._adaptive_decision("удали это")
    assert decision is not None and decision.route.value == "deep_first"

    def boom(*a, **k):
        raise AssertionError("must not reclassify after the reply")

    monkeypatch.setattr(app_module, "classify", boom)
    env = app_module._adaptive_envelope("удали это", "хорошо", decision=decision)
    assert env.route.value == "deep_first" and env.status.value == "deep_unchecked"


def test_decision_flag_off_and_failure_are_none(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_ANSWER_CHAT", "0")
    assert app_module._adaptive_decision("привет") is None
    monkeypatch.delenv("ADAPTIVE_ANSWER_CHAT")
    monkeypatch.setattr(
        app_module, "classify",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("core down")),
    )
    before = app_module._adaptive_errors
    assert app_module._adaptive_decision("привет") is None
    assert app_module._adaptive_errors == before + 1


@pytest.mark.asyncio
async def test_llm_reasoning_effort_only_for_reasoning_models(monkeypatch):
    from types import SimpleNamespace

    from core import llm as llm_module

    seen = {}

    class _Completions:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    monkeypatch.delenv("CHAT_OPENAI_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.6-terra")
    await llm_module.llm_chat_response(
        [{"role": "user", "content": "x"}], client=client, reasoning_effort="high"
    )
    assert seen["reasoning_effort"] == "high"
    monkeypatch.setenv("OPENAI_MODEL", "some-plain-model")
    seen.clear()
    await llm_module.llm_chat_response(
        [{"role": "user", "content": "x"}], client=client, reasoning_effort="high"
    )
    assert "reasoning_effort" not in seen  # omitted, never a provider rejection


@pytest.mark.asyncio
async def test_agent_deep_route_forces_recall_and_high_effort(monkeypatch):
    """Terse action would skip recall in AUTO; deep route must not."""
    import asyncio as _asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import simple_chat_agent as chat_module
    from core.adaptive_answer import Route
    from core.config import get_config
    from core.types import ContextResult
    from simple_chat_agent import SimpleChatAgent

    get_config.cache_clear()
    monkeypatch.setenv("FRACTAL_MEMORY_RECALL", "auto")
    monkeypatch.setattr(chat_module, "read_erasure_state", AsyncMock(return_value=(0, False)))
    monkeypatch.setattr(chat_module, "require_erasure_state", AsyncMock())
    monkeypatch.setattr(chat_module, "spawn", lambda coro, **k: coro.close())
    seen = {}

    class _Memory:
        user_id = "owner-route-test"
        graphiti = object()

        async def build_context_for_query(self, *args, **kwargs):
            seen["max_tokens"] = kwargs.get("max_tokens")
            return ContextResult(text="память", token_estimate=1, sources={})

    async def fake_llm(messages, context, client=None, **kwargs):
        seen["effort"] = kwargs.get("reasoning_effort")
        return "хорошо"

    monkeypatch.setattr(chat_module, "llm_chat_response", fake_llm)
    try:
        agent = SimpleChatAgent(SimpleNamespace(), _Memory())
        reply, _, _ = await agent.answer_core("удали это", route=Route.DEEP_FIRST)
    finally:
        get_config.cache_clear()
    assert reply == "хорошо"
    assert seen == {"max_tokens": 4000, "effort": "high"}
    _asyncio.get_event_loop_policy()  # keep import used on all runners
