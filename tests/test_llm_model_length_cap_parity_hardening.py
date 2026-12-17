"""Model-name length bound must agree on every surface.

Probed 2026-12-17: config accepted model names up to 200 chars, the
memory doctor attested "ok" up to 256, model_policy/embeddings allow
256, but llm._clean_model_name silently discarded env names over 128
chars and _select_model_for_context substituted the default model --
a configured 129-200 char OPENAI_MODEL (or {CTX}_OPENAI_MODEL, which
has no config path at all) never answered, under an "ok" attestation.
All surfaces now share model_policy.MAX_MODEL_CHARS (256).
"""
import pytest

from core.config import LLMSettings
from core.llm import _clean_model_name, _select_model_for_context
from core.memory_doctor import _is_clean_model_name
from core.model_policy import MAX_MODEL_CHARS, is_reasoning_model


def _name(n: int) -> str:
    return "gpt-" + "x" * (n - 4)


@pytest.mark.parametrize("n", [5, 64, 128, 129, 150, 200, 201, 255, 256])
def test_configured_length_kept_everywhere(n, monkeypatch):
    name = _name(n)
    assert _is_clean_model_name(name)
    is_reasoning_model(name)  # must not raise
    assert _clean_model_name(name) == name
    monkeypatch.setenv("OPENAI_MODEL", name)
    assert _select_model_for_context(None) == name
    monkeypatch.setenv("CHAT_OPENAI_MODEL", name)
    assert _select_model_for_context("chat") == name
    settings = LLMSettings(openai_model=name, embedding_model=name)
    assert settings.openai_model == name
    assert settings.embedding_model == name


@pytest.mark.parametrize("n", [257, 300, 1000])
def test_overlong_refused_everywhere(n, monkeypatch):
    name = _name(n)
    assert not _is_clean_model_name(name)
    with pytest.raises((TypeError, ValueError)):
        is_reasoning_model(name)
    assert _clean_model_name(name) == ""
    monkeypatch.setenv("OPENAI_MODEL", name)
    assert _select_model_for_context(None) != name
    with pytest.raises(ValueError):
        LLMSettings(openai_model=name)


def test_bound_is_the_shared_constant():
    assert MAX_MODEL_CHARS == 256
    assert _clean_model_name(_name(MAX_MODEL_CHARS)) == _name(MAX_MODEL_CHARS)
    assert _clean_model_name(_name(MAX_MODEL_CHARS + 1)) == ""


def test_honest_names_unchanged(monkeypatch):
    for name in ("gpt-5", "openai/gpt-5", "text-embedding-3-small"):
        assert _is_clean_model_name(name)
        assert _clean_model_name(name) == name
        monkeypatch.setenv("OPENAI_MODEL", name)
        assert _select_model_for_context(None) == name
