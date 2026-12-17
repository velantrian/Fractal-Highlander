"""EB-EF: app.py / core.llm / bootstrap boundary hardening.

Probes that failed before: non-ASCII bearer token raised TypeError (500
instead of 401), whitespace/huge/extra-field requests were accepted,
``hard="yes"`` armed a hard delete, garbage FRACTAL_MAX_UPLOAD_BYTES
500'd every upload, size checks ran after unbounded reads, LLM messages
could be a bare string/None, context=123 and reasoning_effort=[...]
crashed, list content was returned as ``str``, and provider error text
(which can echo credentials) was written to the log.
"""

import logging
import os
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

import app as app_module
from app import ChatRequest, DeleteRequest, RememberRequest, require_api_token
from core import bootstrap, llm


# --- EB: request models -------------------------------------------------

def test_chat_whitespace_huge_and_extra_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(message="   ")
    with pytest.raises(ValidationError):
        ChatRequest(message="x" * 100_001)
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", admin=True)
    assert ChatRequest(message=" hi ").message == " hi "


def test_remember_caps_and_blank():
    with pytest.raises(ValidationError):
        RememberRequest(text=" ")
    with pytest.raises(ValidationError):
        RememberRequest(text="ok", source_description="y" * 513)


def test_delete_hard_is_strict_bool_and_uuid_cleaned():
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="u", hard="yes")
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="u", hard=1)
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="u", hardd=True)
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="a\nb")
    assert DeleteRequest(uuid=" u ", hard=True).uuid == "u"


@pytest.mark.asyncio
async def test_non_ascii_token_is_401_not_type_error(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_TOKEN", "tok")
    with pytest.raises(HTTPException) as exc:
        await require_api_token("Bearer éé")
    assert exc.value.status_code == 401
    assert await require_api_token("Bearer tok") is None


def test_max_upload_bytes_garbage_env_and_clamp(monkeypatch):
    monkeypatch.setenv("FRACTAL_MAX_UPLOAD_BYTES", "garbage")
    assert app_module._max_upload_bytes() == 10 * 1024 * 1024
    monkeypatch.setenv("FRACTAL_MAX_UPLOAD_BYTES", "-5")
    assert app_module._max_upload_bytes() == 1
    monkeypatch.setenv("FRACTAL_MAX_UPLOAD_BYTES", str(10**12))
    assert app_module._max_upload_bytes() == 100 * 1024 * 1024


def test_validation_error_does_not_echo_payload(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRACTAL_API_TOKEN", "tok")
    client = TestClient(app_module.app, raise_server_exceptions=False)
    resp = client.post(
        "/chat",
        headers={"Authorization": "Bearer tok"},
        json={"message": "x" * 200_000},
    )
    assert resp.status_code == 422
    assert len(resp.text) < 1000


# --- EC/EF: core.llm ------------------------------------------------------

def _client(content="ok", error=None):
    class _Completions:
        async def create(self, **kwargs):
            if error is not None:
                raise error
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")]
            )

    return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["hello", None, [], [123], [{"role": "root", "content": "x"}],
                                 [{"role": "user", "content": 123}]])
async def test_llm_messages_dirty_types_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        await llm.llm_chat_response(bad, client=_client())


@pytest.mark.asyncio
async def test_llm_context_and_effort_dirty_types_do_not_crash():
    with pytest.raises(TypeError):
        await llm.llm_chat_response(
            [{"role": "user", "content": "x"}], context=123, client=_client()
        )
    # Unhashable effort is omitted, not a TypeError.
    out = await llm.llm_chat_response(
        [{"role": "user", "content": "x"}],
        reasoning_effort=["high"], client=_client(),
    )
    assert out == "ok"


@pytest.mark.asyncio
async def test_llm_malformed_content_rejected():
    with pytest.raises(RuntimeError):
        await llm.llm_chat_response(
            [{"role": "user", "content": "x"}], client=_client(content=["a"])
        )


@pytest.mark.asyncio
async def test_provider_error_secret_not_logged(caplog):
    with caplog.at_level(logging.ERROR, logger="core.llm"):
        with pytest.raises(RuntimeError):
            await llm.llm_chat_response(
                [{"role": "user", "content": "x"}],
                client=_client(error=RuntimeError("auth key=sk-SECRET123")),
            )
    assert "sk-SECRET123" not in caplog.text


def test_model_env_with_newline_ignored(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "evil\nmodel")
    monkeypatch.delenv("CHAT_OPENAI_MODEL", raising=False)
    assert "\n" not in llm._select_model_for_context("chat")


def test_whitespace_api_key_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm, "_aclient", None)
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert llm.get_async_client() is None


# --- ED: bootstrap --------------------------------------------------------

@pytest.mark.asyncio
async def test_bootstrap_missing_client_is_clear_error(monkeypatch):
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: None)
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_none_ready_is_clear_error(monkeypatch):
    class _Client:
        async def ensure_ready(self):
            return None

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Client())
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()
