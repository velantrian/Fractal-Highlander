"""LLM logger surface: hostile logger cannot mask the real outcome.

Probed 2026-12-17 (HOLES=9/9): every logger.warning/error in core.llm
was unguarded. A hostile or broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException(secret) escaped
verbatim -- "no key" stopped returning None, a sanitised provider
failure became the logger's exception (secret included), and a real
timeout was masked. Same hostile-logger class as authorship. The
honest logger must still be called, and genuine provider failures
must still fail with the sanitised RuntimeError.
"""
import asyncio

import pytest

from core import llm

SECRET = "SECRET-XYZ"


class Boom(BaseException):
    pass


class EvilLogger:
    def __init__(self, exc):
        self.exc = exc

    def warning(self, *args, **kwargs):
        raise self.exc

    def error(self, *args, **kwargs):
        raise self.exc


EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
        asyncio.CancelledError(SECRET), RuntimeError(SECRET)]


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_logger_cannot_mask_missing_key(monkeypatch, exc):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "logger", EvilLogger(exc))
    assert llm.get_async_client() is None


def _client(create):
    class Comp:
        pass

    Comp.create = staticmethod(create)

    class Chat:
        completions = Comp()

    class Client:
        chat = Chat()

    return Client()


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_logger_cannot_mask_provider_failure(monkeypatch, exc):
    monkeypatch.setattr(llm, "logger", EvilLogger(exc))

    def create(**kwargs):
        raise ValueError("provider " + SECRET)

    with pytest.raises(RuntimeError, match="provider failed") as info:
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}], client=_client(create)))
    assert SECRET not in str(info.value)


def test_hostile_logger_cannot_mask_timeout(monkeypatch):
    monkeypatch.setattr(llm, "logger", EvilLogger(Boom(SECRET)))

    async def create(**kwargs):
        await asyncio.sleep(5)

    with pytest.raises(RuntimeError, match="timed out") as info:
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_client(create), timeout_seconds=0.05))
    assert SECRET not in str(info.value)


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def warning(self, *args, **kwargs):
            calls.append(args)

        def error(self, *args, **kwargs):
            calls.append(args)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "logger", Honest())
    assert llm.get_async_client() is None
    assert calls and "OPENAI_API_KEY" in calls[0][0]
