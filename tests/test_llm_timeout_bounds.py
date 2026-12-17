"""LLM call deadline + summarize honesty (no error text as memory)."""
import asyncio

import pytest

from core import llm
from core.adaptive_answer import Route, route_plan


class _Resp:
    def __init__(self, content="ok", choices=True):
        self.choices = (
            [type("C", (), {"message": type("M", (), {"content": content})(), "finish_reason": "stop"})()]
            if choices else []
        )


def _client(handler):
    class Completions:
        create = staticmethod(handler)

    class Chat:
        completions = Completions()

    class Client:
        chat = Chat()

    return Client()


@pytest.mark.asyncio
async def test_hanging_provider_times_out_instead_of_holding_fast_answer():
    async def hang(**kw):
        await asyncio.sleep(3600)

    with pytest.raises(RuntimeError, match="timed out"):
        await llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_client(hang), timeout_seconds=0.05,
        )


@pytest.mark.asyncio
async def test_empty_choices_is_a_clear_error_not_index_error():
    async def empty(**kw):
        return _Resp(choices=False)

    with pytest.raises(RuntimeError, match="no choices"):
        await llm.llm_chat_response(
            [{"role": "user", "content": "hi"}], client=_client(empty)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, 10_000])
async def test_invalid_timeout_rejected_before_any_call(bad):
    async def ok(**kw):  # pragma: no cover - must not be reached
        return _Resp()

    with pytest.raises(ValueError):
        await llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_client(ok), timeout_seconds=bad,
        )


@pytest.mark.asyncio
async def test_summarize_failure_raises_instead_of_returning_error_text():
    async def boom(**kw):
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="summarize provider failed"):
        await llm.llm_summarize(["fact"], client=_client(boom))


@pytest.mark.asyncio
async def test_summarize_input_is_bounded_and_validated():
    seen = {}

    async def capture(**kw):
        seen["prompt"] = kw["messages"][-1]["content"]
        return _Resp("- insight")

    out = await llm.llm_summarize(["x" * 100_000] * 5, client=_client(capture))
    assert out == "- insight"
    assert len(seen["prompt"]) < llm.MAX_SUMMARIZE_CHARS + 1_000
    assert "truncated" in seen["prompt"]

    with pytest.raises(TypeError):
        await llm.llm_summarize([123], client=_client(capture))
    with pytest.raises(ValueError):
        await llm.llm_summarize(["  ", ""], client=_client(capture))


def test_route_plans_bound_the_provider_call_by_route():
    fast = route_plan(Route.FAST).llm_timeout_seconds
    background = route_plan(Route.FAST_WITH_BACKGROUND_CHECK).llm_timeout_seconds
    deep = route_plan(Route.DEEP_FIRST).llm_timeout_seconds
    assert 0 < fast < background < deep <= llm.MAX_TIMEOUT_SECONDS
