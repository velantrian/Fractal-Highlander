"""Empty-segment / dangling-joiner hardening for core/model_policy.py.

Bracket/quote wraps ("[gpt-5]") are refused by the wrap-twin axis in
_reject_dirty. The neighbouring malformations still slipped through
is_reasoning_model: a leading provider separator attested True over
an empty provider ("/gpt-5", ":gpt-5", ".gpt-5"), an empty interior
segment did too ("openai//gpt-5", "gpt-5..terra"), and a dangling
joiner was inconsistent ("-gpt-5" silently False, "_gpt-5" True,
"gpt-5-"/"gpt-5_" True). A trailing separator was already refused;
the same malformation at the other edge or in the middle must refuse
loudly too -- llm._clean_model_name turns the ValueError into a safe
env fallback instead of sending a malformed name to the provider.

Honest spellings stay: provider separators, "gpt-5:free", underscore
forms, "my-gpt-5"/"gpt-50" non-reasoning, empty name False, unknown
context falling back to the chat model by design.
"""

import pytest

from core.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)

_EMPTY_SEGMENT = [
    "/gpt-5", ":gpt-5", ".gpt-5", "\\gpt-5", "|gpt-5", "@gpt-5",
    "//gpt-5", "openai//gpt-5", "gpt-5//terra", "gpt-5..terra",
    "gpt-5/", "gpt-5.", "/o3-mini", "openai/:gpt-5",
]

_DANGLING_JOINER = ["-gpt-5", "_gpt-5", "gpt-5-", "gpt-5_",
                    "-o3-mini", "o3-mini-", "_o4", "o4_"]


@pytest.mark.parametrize("model", _EMPTY_SEGMENT + _DANGLING_JOINER)
def test_malformed_model_edges_refused_loudly(model):
    with pytest.raises(ValueError):
        is_reasoning_model(model)


@pytest.mark.parametrize("model", [
    "gpt-5", "gpt-5.6-terra", "openai/gpt-5.6-terra", "gpt-5:free",
    "o3_mini", "openai\\gpt-5", "openai.gpt-5", "azure/o3-mini",
    "~openai/gpt-5",
])
def test_honest_reasoning_spellings_still_recognised(model):
    assert is_reasoning_model(model)


@pytest.mark.parametrize("model", [
    "my-gpt-5", "gpt-50", "o10", "gpt-4o-mini",
    "text-embedding-3-small", "command-r+", "",
])
def test_honest_non_reasoning_still_false(model):
    assert not is_reasoning_model(model)


def test_context_fallback_unchanged_by_design():
    assert default_model_for_context("summary") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("chat") == DEFAULT_CHAT_MODEL
