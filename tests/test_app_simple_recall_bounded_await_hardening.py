"""app transcribe + simple_chat_agent recall must actually be bounded.

Probed 2026-12-16 (red probe, budget 0.2s): both sites used plain
``asyncio.wait_for``. A provider/recall swallowing ``CancelledError``
attested a FORGED result after the budget (transcribe 200, recall
status OK) and a swallowing loop attested LATE at ~1.0s (5x budget);
a driver-raised ``TimeoutError`` masqueraded as budget expiry
(504 / DEGRADED_TIMEOUT) and a self-cancel escaped as outer
cancellation. core/bootstrap.py was already on bounded_await with
cancellation tests (test_bootstrap_cancel_swallow_hardening.py); the
forged-return case is pinned here too.

Now both sites use ``core.driver_bounds.bounded_await``: real expiry
is TimeoutError (504 / DEGRADED_TIMEOUT), driver failure is
RuntimeError (honest 502 / DEGRADED_ERROR), abandoned forged/late
results are discarded, outer cancellation propagates (never 504,
never degraded). Honest paths and budgets are unchanged
(transcribe 120.0s, recall = configured recall_timeout).
"""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from tests.helpers.fence import mock_chat_erasure  # noqa: F401

import app as appmod
import simple_chat_agent as chat
from core import bootstrap, llm
from core.conversation_buffer import clear_user_buffer
from core.types import ContextResult
from simple_chat_agent import SimpleChatAgent

MARKER = "provider-secret-marker"
BUDGET = 0.2


async def _forge(value):
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return value


async def _hang(value):
    for _ in range(20):  # ~1s swallowing every cancel
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return value


async def _honest_slow(value):
    await asyncio.sleep(10)
    return value


async def _driver_timeout():
    raise TimeoutError(MARKER)


async def _self_cancel():
    raise asyncio.CancelledError()


# --- app.py transcribe ---------------------------------------------------

def _transcribe(monkeypatch, fn):
    monkeypatch.setattr(appmod, "_TRANSCRIBE_TIMEOUT_SECONDS", BUDGET)
    client = SimpleNamespace(audio=SimpleNamespace(
        transcriptions=SimpleNamespace(create=lambda **kw: fn())))
    monkeypatch.setattr(llm, "get_async_client", lambda: client)
    upload = SimpleNamespace(
        filename="voice.webm", read=AsyncMock(return_value=b"audio"))
    return appmod.transcribe_audio(upload)


def test_transcribe_budget_unchanged():
    assert appmod._TRANSCRIBE_TIMEOUT_SECONDS == 120.0


@pytest.mark.asyncio
async def test_transcribe_honest_ok(monkeypatch):
    async def ok():
        return SimpleNamespace(text="hello")

    assert await _transcribe(monkeypatch, ok) == {"text": "hello"}


@pytest.mark.asyncio
@pytest.mark.parametrize("fn", [
    lambda: _honest_slow(SimpleNamespace(text="LATE")),
    lambda: _forge(SimpleNamespace(text="FORGED")),
    lambda: _hang(SimpleNamespace(text="LATE")),
])
async def test_transcribe_timeout_forge_late_never_attest(monkeypatch, fn):
    start = time.monotonic()
    with pytest.raises(HTTPException) as caught:
        await _transcribe(monkeypatch, fn)
    assert caught.value.status_code == 504
    # Budget + short grace, never the swallowing loop's ~1s.
    assert time.monotonic() - start < 0.8


@pytest.mark.asyncio
@pytest.mark.parametrize("fn", [_driver_timeout, _self_cancel])
async def test_transcribe_driver_failure_is_502_not_504(monkeypatch, fn):
    with pytest.raises(HTTPException) as caught:
        await _transcribe(monkeypatch, fn)
    assert caught.value.status_code == 502
    assert MARKER not in str(caught.value.detail)


@pytest.mark.asyncio
async def test_transcribe_outer_cancel_propagates(monkeypatch):
    task = asyncio.ensure_future(
        _transcribe(monkeypatch, lambda: _hang(SimpleNamespace(text="LATE"))))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- simple_chat_agent recall ---------------------------------------------

def _agent(monkeypatch, fn, user_id):
    clear_user_buffer(user_id)
    monkeypatch.setattr(chat, "should_recall", lambda *a, **k: (True, "test"))
    monkeypatch.setattr(chat, "get_config", lambda: SimpleNamespace(
        app=SimpleNamespace(max_chat_turn_chars=100000, max_context_tokens=2000),
        memory=SimpleNamespace(recall_mode="always",
                               recall_timeout_seconds=BUDGET)))
    monkeypatch.setattr(chat, "llm_chat_response",
                        AsyncMock(return_value="reply"))
    monkeypatch.setattr(chat, "spawn", lambda coro, **k: coro.close())
    memory = SimpleNamespace(
        user_id=user_id, graphiti=object(),
        build_context_for_query=lambda *a, **k: fn())
    return SimpleChatAgent(object(), memory)


@pytest.mark.asyncio
async def test_recall_honest_ok(monkeypatch):
    async def ok():
        return ContextResult(text="real memory", token_estimate=1)

    agent = _agent(monkeypatch, ok, "bounded-recall-ok")
    _, _, ctx = await agent.answer_core("hello recall")
    assert ctx.receipt.status == "OK"
    assert "real memory" in ctx.text
    clear_user_buffer("bounded-recall-ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("fn", [
    lambda: _honest_slow(ContextResult(text="LATE-MEM", token_estimate=1)),
    lambda: _forge(ContextResult(text="FORGED-MEM", token_estimate=1)),
    lambda: _hang(ContextResult(text="LATE-MEM", token_estimate=1)),
])
async def test_recall_timeout_forge_late_degrade_timeout(monkeypatch, fn):
    agent = _agent(monkeypatch, fn, "bounded-recall-timeout")
    start = time.monotonic()
    _, _, ctx = await agent.answer_core("hello recall")
    assert ctx.receipt.status == "DEGRADED_TIMEOUT"
    assert "FORGED" not in ctx.text and "LATE" not in ctx.text
    assert time.monotonic() - start < 0.8
    clear_user_buffer("bounded-recall-timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize("fn", [_driver_timeout, _self_cancel])
async def test_recall_driver_failure_is_degraded_error(monkeypatch, fn):
    agent = _agent(monkeypatch, fn, "bounded-recall-error")
    _, _, ctx = await agent.answer_core("hello recall")
    assert ctx.receipt.status == "DEGRADED_ERROR"
    assert MARKER not in ctx.text
    clear_user_buffer("bounded-recall-error")


@pytest.mark.asyncio
async def test_recall_outer_cancel_propagates_not_degraded(monkeypatch):
    agent = _agent(
        monkeypatch,
        lambda: _hang(ContextResult(text="LATE-MEM", token_estimate=1)),
        "bounded-recall-cancel")
    task = asyncio.ensure_future(agent.answer_core("hello recall"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    clear_user_buffer("bounded-recall-cancel")


# --- bootstrap forged return (complement to existing cancel tests) -------

@pytest.mark.asyncio
async def test_bootstrap_forged_ready_never_attested(monkeypatch):
    class _Forge:
        async def ensure_ready(self):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return object()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", BUDGET)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Forge())
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="in time"):
        await bootstrap.ensure_graphiti_ready()
    assert time.monotonic() - start < 0.8
