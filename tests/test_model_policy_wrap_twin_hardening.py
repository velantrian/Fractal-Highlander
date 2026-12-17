"""Bracket/quote-wrapped and sentence-punctuated model/context twins.

Copy-paste malformations passed _reject_dirty (plain printable ASCII), so
"[gpt-5]" / "'gpt-5'" / "gpt-5," silently lost reasoning handling and
"[summary]" / "summary." silently rerouted to the expensive chat model.
Like the invisible/separator twins they must refuse loudly; llm's
_clean_model_name already turns that ValueError into a safe env fallback
instead of sending the malformed name to the API. Honest spellings with
"+" ("command-r+") and "~" provider prefixes stay legal.
"""

import pytest

from core.model_policy import (
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)

WRAPS = ["[{}]", "({})", "{{{}}}", "<{}>", "'{}'", '"{}"', "`{}`"]
TAILS = ["]", ")", "}", ">", ",", ";", "!", "?", "*", "#", "$", "%",
         "&", "^", "="]


@pytest.mark.parametrize("wrap", WRAPS)
def test_wrapped_reasoning_model_refused(wrap):
    with pytest.raises(ValueError):
        is_reasoning_model(wrap.format("gpt-5"))


@pytest.mark.parametrize("tail", TAILS)
def test_punctuated_reasoning_model_refused(tail):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + tail)


@pytest.mark.parametrize("wrap", WRAPS)
def test_wrapped_summary_context_refused(wrap):
    with pytest.raises(ValueError):
        default_model_for_context(wrap.format("summary"))


@pytest.mark.parametrize("tail", TAILS)
def test_punctuated_summary_context_refused(tail):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + tail)


@pytest.mark.parametrize("model", [
    "openai/[gpt-5]",
    "[openai/gpt-5]",
    "gpt-5[free]",
    "gpt-5(free)",
    "gpt-5.6-terra]",
    "gpt-5.6-\U0001f680]",  # non-ASCII path must refuse too
])
def test_embedded_wrap_refused(model):
    with pytest.raises(ValueError):
        is_reasoning_model(model)


def test_honest_spellings_stay_legal():
    assert default_model_for_context("summary") == DEFAULT_SUMMARY_MODEL
    assert is_reasoning_model("gpt-5.6-terra") is True
    assert is_reasoning_model("gpt-5.6-\U0001f680") is True
    assert is_reasoning_model("openai/gpt-5") is True
    assert is_reasoning_model("~openai/gpt-5") is True
    assert is_reasoning_model("command-r+") is False
    assert is_reasoning_model("gpt-50") is False
    assert is_reasoning_model("my-gpt-5") is False
