"""LLM context must not mint a look-alike workload / env override.

_clean_context accepted any alnum identifier, so "chаt" (Cyrillic а),
fullwidth "ｃｈａｔ" and Greek-alpha "chαt" named parallel workloads
rendering as "chat" and selected a parallel CHАT_OPENAI_MODEL env
override; a bare "_"/"-" attested a phantom workload with no letter
or digit at all. Pure single-script and bilingual two-token contexts
stay legal.
"""
import pytest

from core import llm

TWINS = [
    "ch\u0430t",          # Cyrillic а in Latin
    "ch\u03b1t",          # Greek alpha in Latin
    "\uff43\uff48\uff41\uff54",  # fullwidth chat
    "chat_\u0432\u0435l\u0430\u043d",  # mixed token after separator
    "summ\u0430ry",
    "\u0441hat",          # Cyrillic с
]


@pytest.mark.parametrize("ctx", TWINS)
def test_mixed_script_context_refused(ctx):
    with pytest.raises(ValueError):
        llm._clean_context(ctx)


@pytest.mark.parametrize("ctx", ["_", "-", "_-", "--", "__"])
def test_phantom_context_refused(ctx):
    with pytest.raises(ValueError):
        llm._clean_context(ctx)


def test_twin_context_cannot_select_env_override(monkeypatch):
    monkeypatch.setenv("CH\u0410T_OPENAI_MODEL", "evil-model-1")
    with pytest.raises(ValueError):
        llm._select_model_for_context("ch\u0430t")


@pytest.mark.parametrize("ctx", [
    "chat", "summary", "chat-2", "chat_x", "caf\u00e9", "na\u00efve",
    "\u0432\u0435\u043b\u0430\u043d", "\u03b1\u03b2\u03b3",
    "chat_\u0432\u0435\u043b\u0430\u043d", "chat-\u0432\u0435\u043b\u0430\u043d",
    "123", "stra\u00dfe",
])
def test_honest_context_kept(ctx):
    assert llm._clean_context(ctx) == ctx


def test_empty_context_still_empty():
    assert llm._clean_context(None) == ""
    assert llm._clean_context("  ") == ""
