"""Invisible-only LLM content must not attest as answer/fact/message.

strip() keeps blank glyphs (U+2800 braille blank, Hangul fillers),
private-use Co, noncharacters Cn and combining marks, so a provider
reply of "⠀⠀" was returned as the assistant's answer (persistable as
memory), invisible-only facts entered the consolidation prompt, an
invisible-only message was sent, "chatᅟ" passed the context identifier
check and crashed later in model_policy, and an invisible-only API key
counted as present and crashed inside the SDK.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core import llm

INVISIBLE = [
    "\u2800", "\ue000", "\ufffe", "\ufffc", "\u115f", "\u1160",
    "\u034f", "\u0301", "\u17b4", "\ufe0f", "\U000e0100", "\u200d",
    "\u3164", "\uffa0",
]


def _resp(content):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop",
        message=SimpleNamespace(content=content))])


def _client(content="ok", capture=None):
    class Fake:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    if capture is not None:
                        capture.update(kw)
                    return _resp(content)
    return Fake()


@pytest.mark.parametrize("ch", INVISIBLE)
def test_invisible_only_provider_reply_refused(ch):
    with pytest.raises(RuntimeError):
        llm._first_choice_text(_resp(ch * 3), what="chat")


@pytest.mark.parametrize("content", ["привет", "❤️", "…", "42", "café", "```"])
def test_visible_reply_kept(content):
    assert llm._first_choice_text(_resp(content), what="chat") == content


@pytest.mark.parametrize("ch", INVISIBLE)
def test_invisible_only_fact_not_summarised(ch):
    with pytest.raises(ValueError):
        asyncio.run(llm.llm_summarize([ch * 2], client=_client()))


def test_invisible_fact_skipped_beside_real_fact():
    capture = {}
    out = asyncio.run(llm.llm_summarize(
        ["\u2800\u2800", "real fact"], client=_client(capture=capture)))
    assert out == "ok"
    assert "real fact" in capture["messages"][-1]["content"]


@pytest.mark.parametrize("ch", INVISIBLE)
def test_invisible_only_message_refused(ch):
    with pytest.raises(TypeError):
        llm._validate_messages([{"role": "user", "content": ch}])


def test_visible_message_kept():
    msgs = [{"role": "user", "content": "❤️"}]
    assert llm._validate_messages(msgs) == msgs


@pytest.mark.parametrize("ch", ["\u115f", "\u1160", "\u3164", "\uffa0"])
def test_blank_glyph_context_refused_here(ch):
    with pytest.raises(ValueError):
        llm._clean_context("chat" + ch)


def test_honest_context_kept():
    assert llm._clean_context("summary") == "summary"
    assert llm._select_model_for_context("summary")


@pytest.mark.parametrize("key", ["\u2800\ue000", "sk-test\u2800", "\u0301"])
def test_invisible_api_key_treated_as_absent(monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(llm, "_aclient", None)
    assert llm.get_async_client() is None


def test_chat_invisible_reply_raises_not_persists():
    with pytest.raises(RuntimeError):
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_client(content="\u2800\u2800")))
