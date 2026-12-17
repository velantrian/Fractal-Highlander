"""LLM identity surfaces must not attest phantom/twin model or API key.

core/llm.py predates the visible-base wave: _clean_model_name accepted
"$", "...", "€", "-" and a lone visible Mc vowel sign as a model name
(sent to the provider, written to logs), and get_async_client accepted
an API key with an Mc-virama / Me / variation-selector suffix -- an
invisible twin credential -- or a bare "$"/"..." phantom key counted
as configured. Prose is deliberately untouched: "…" / "```" replies
stay legal (see test_llm_invisible_blank_hardening).
"""
import pytest

from core import llm

VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6" \
          "\U0001193d\U0001d165\U0001d16d"


@pytest.mark.parametrize("name", ["$", "...", "€", "£", "-", "_", "!!!",
                                  "\u093e", "\u20e5", "\ufe0f"])
def test_phantom_model_name_ignored(name):
    assert llm._clean_model_name(name) == ""


@pytest.mark.parametrize("ch", list(VIRAMAS) + ["\u20e5", "\ufe0f"])
def test_twin_model_name_ignored(ch):
    assert llm._clean_model_name("gpt-5" + ch) == ""


@pytest.mark.parametrize("name", ["gpt-5", "gpt-5.5", "o3", "gpt_5",
                                  "claude-sonnet-4-5", "5", "\u0915\u093e"])
def test_honest_model_name_kept(name):
    assert llm._clean_model_name(name) == name


def test_phantom_env_model_falls_back(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "$")
    assert llm._select_model_for_context("chat") != "$"


@pytest.mark.parametrize("ch", list(VIRAMAS) + ["\u20e5", "\ufe0f",
                                                "\U000e0100"])
def test_twin_api_key_treated_as_absent(monkeypatch, ch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test123" + ch)
    monkeypatch.setattr(llm, "_aclient", None)
    assert llm.get_async_client() is None


@pytest.mark.parametrize("key", ["$", "...", "€", "\u093e"])
def test_phantom_api_key_treated_as_absent(monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(llm, "_aclient", None)
    assert llm.get_async_client() is None


def test_prose_punctuation_reply_still_legal():
    from types import SimpleNamespace
    resp = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop",
        message=SimpleNamespace(content="…"))])
    assert llm._first_choice_text(resp, what="chat") == "…"
