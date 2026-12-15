"""Rate-limit retry bounds + chat add_episode is never repeated on 429."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError

from core.rate_limit_retry import _provider_hint_seconds, with_rate_limit_retry


def _err(message="slow down", headers=None):
    response = MagicMock()
    response.headers = headers or {}
    return openai.RateLimitError(message=message, response=response, body=None)


@pytest.fixture
def sleeps():
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    with patch("core.rate_limit_retry.asyncio.sleep", fake_sleep), \
            patch("core.rate_limit_retry.random.random", return_value=0.0):
        yield recorded


def test_provider_hints_parse_units():
    assert _provider_hint_seconds(_err("Please try again in 500ms.")) == pytest.approx(0.5)
    assert _provider_hint_seconds(_err("Please try again in 1.5s.")) == pytest.approx(1.5)
    assert _provider_hint_seconds(_err("Please try again in 6m0s.")) == pytest.approx(360.0)
    assert _provider_hint_seconds(_err("Please try again in 2 minutes.")) == pytest.approx(120.0)
    assert _provider_hint_seconds(_err("slow down")) is None
    # Retry-After header wins over prose.
    assert _provider_hint_seconds(
        _err("Please try again in 1s.", {"retry-after": "7"})) == pytest.approx(7.0)


@pytest.mark.asyncio
async def test_huge_hint_fails_fast_instead_of_sleeping_an_hour(sleeps):
    op = AsyncMock(side_effect=[_err("Please try again in 3600s."), "ok"])
    with pytest.raises(openai.RateLimitError):
        await with_rate_limit_retry(lambda: op(), op_name="x")
    assert op.call_count == 1 and sleeps == []


@pytest.mark.asyncio
async def test_total_sleep_budget_bounds_default_backoff(sleeps):
    op = AsyncMock(side_effect=[_err() for _ in range(12)])
    with pytest.raises(openai.RateLimitError):
        await with_rate_limit_retry(lambda: op(), op_name="x")
    assert sum(sleeps) <= 90.0  # was 240s of sleep across 12 attempts
    assert op.call_count < 12


@pytest.mark.asyncio
async def test_short_hint_is_honoured(sleeps):
    op = AsyncMock(side_effect=[_err("Please try again in 500ms."), "ok"])
    assert await with_rate_limit_retry(lambda: op(), op_name="x") == "ok"
    assert sleeps == [pytest.approx(1.0)]  # 0.5 hint + 0.5 buffer, not 2s backoff


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [
    {"max_attempts": 0}, {"max_attempts": True}, {"base_sleep": 0},
    {"base_sleep": float("nan")}, {"max_sleep": -1}, {"max_total_sleep": float("inf")},
])
async def test_invalid_bounds_rejected_before_any_call(kwargs):
    op = AsyncMock(return_value="ok")
    with pytest.raises(ValueError):
        await with_rate_limit_retry(lambda: op(), op_name="x", **kwargs)
    op.assert_not_called()


@pytest.mark.asyncio
async def test_async_callback_is_awaited(sleeps):
    seen = []

    async def callback(seconds, attempt):
        seen.append((seconds, attempt))

    op = AsyncMock(side_effect=[_err("Please try again in 0.1s."), "ok"])
    assert await with_rate_limit_retry(
        lambda: op(), op_name="x", on_rate_limit=callback) == "ok"
    assert seen and seen[0][1] == 1


@pytest.mark.asyncio
async def test_chat_persist_does_not_retry_add_episode_on_rate_limit(monkeypatch):
    """A 429 may surface after the turn was stored; repeating duplicates memory."""
    import simple_chat_agent as sca

    graphiti = MagicMock()
    graphiti.add_episode = AsyncMock(
        side_effect=GraphitiRateLimitError("Please try again in 0.01s."))
    agent = sca.SimpleChatAgent.__new__(sca.SimpleChatAgent)
    agent.memory = SimpleNamespace(graphiti=graphiti, user_id="owner")

    async def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr(sca, "require_erasure_state", _noop)
    monkeypatch.setattr(sca, "require_group_writable", _noop)
    monkeypatch.setattr(sca, "live_previous_episode_uuids",
                        AsyncMock(return_value=None))
    monkeypatch.setattr(sca, "get_config", lambda: SimpleNamespace(
        memory=SimpleNamespace(personal_group_id="personal")))

    with pytest.raises(sca.ChatWriteOutcomeUnknown):
        await agent._persist_episode(
            name="chat_turn", body="User: hi\nAssistant: hello",
            op_name="add_episode:chat", expected_state=(0, False))
    assert graphiti.add_episode.call_count == 1
