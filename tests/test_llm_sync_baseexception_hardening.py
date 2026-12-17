"""LLM sync surface must not leak forged BaseExceptions.

Probed 2026-12-17 (HOLES=10/11): bounded_await only converts
BaseException raised inside the awaitable, so evaluating
``client.chat.completions.create(...)`` synchronously -- a hostile
``__bool__``/``chat`` property or a sync raise -- escaped verbatim
with its secret message, a sync TimeoutError/CancelledError
masqueraded as budget expiry / outer cancellation, and hostile
``choices``/``finish_reason``/``content`` properties leaked past
``_first_choice_text`` the same way, in both llm_chat_response and
llm_summarize. Honest replies are unchanged.
"""
import asyncio

import pytest

from core.llm import llm_chat_response, llm_summarize

SECRET = "sk-SECRET-do-not-leak"
_MSGS = [{"role": "user", "content": "hello"}]


class _Boom(BaseException):
    pass


_FORGED = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    _Boom(SECRET),
    TimeoutError(SECRET),
    asyncio.CancelledError(SECRET),
]


def _client_with(create):
    completions = type("C", (), {"create": staticmethod(create)})()
    chat = type("Ch", (), {"completions": completions})()
    return type("Cl", (), {"chat": chat})()


def _resp_client(resp):
    async def create(**kwargs):
        return resp

    return _client_with(create)


@pytest.mark.parametrize("exc", _FORGED,
                         ids=[type(e).__name__ for e in _FORGED])
def test_chat_sync_create_forged_clean(exc):
    def create(**kwargs):
        raise exc

    with pytest.raises(RuntimeError, match="provider failed") as caught:
        asyncio.run(llm_chat_response(_MSGS, client=_client_with(create)))
    assert SECRET not in str(caught.value)


def test_chat_hostile_client_surfaces_clean():
    class BoolClient:
        def __bool__(self):
            raise _Boom(SECRET)

    class ChatProp:
        @property
        def chat(self):
            raise KeyboardInterrupt(SECRET)

    for client in (BoolClient(), ChatProp()):
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(llm_chat_response(_MSGS, client=client))
        assert SECRET not in str(caught.value)


def test_chat_hostile_response_surfaces_clean():
    class RespChoices:
        @property
        def choices(self):
            raise _Boom(SECRET)

    class ChoiceFinish:
        @property
        def finish_reason(self):
            raise _Boom(SECRET)

    class Msg:
        @property
        def content(self):
            raise ValueError(SECRET)

    class ChoiceContent:
        finish_reason = "stop"
        message = Msg()

    resps = [
        RespChoices(),
        type("R", (), {"choices": [ChoiceFinish()]})(),
        type("R", (), {"choices": [ChoiceContent()]})(),
    ]
    for resp in resps:
        with pytest.raises(RuntimeError, match="malformed response") as caught:
            asyncio.run(llm_chat_response(_MSGS, client=_resp_client(resp)))
        assert SECRET not in str(caught.value)


def test_summarize_sync_and_response_mirror_clean():
    def create(**kwargs):
        raise _Boom(SECRET)

    class RespChoices:
        @property
        def choices(self):
            raise _Boom(SECRET)

    for client in (_client_with(create), _resp_client(RespChoices())):
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(llm_summarize(["fact one"], client=client))
        assert SECRET not in str(caught.value)


def test_honest_reply_unchanged():
    class Msg:
        content = "honest answer"

    class Choice:
        finish_reason = "stop"
        message = Msg()

    resp = type("R", (), {"choices": [Choice()]})()
    assert asyncio.run(
        llm_chat_response(_MSGS, client=_resp_client(resp))
    ) == "honest answer"
    assert asyncio.run(
        llm_summarize(["fact one"], client=_resp_client(resp))
    ) == "honest answer"
