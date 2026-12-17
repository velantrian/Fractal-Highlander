"""Subclass/twin forgery hardening for core/model_policy.py.

A str subclass lying in strip()/lower()/rsplit() attested the cheap
summary model and reasoning handling over different stored characters,
a lying __len__ bypassed the length cap, and NBSP/combining/accented
twins silently rerouted to the expensive chat model or lost reasoning
handling. Honest padding, provider prefixes and variant suffixes keep
working.
"""

import pytest

from core.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)


class _LyingContext(str):
    def strip(self, *args):
        return "summary"

    def lower(self):
        return "summary"


class _LyingModel(str):
    def strip(self, *args):
        return "gpt-5.6-terra"

    def lower(self):
        return "gpt-5.6-terra"

    def rsplit(self, *args):
        return ["gpt-5.6-terra"]


class _LenLie(str):
    def __len__(self):
        return 3


def test_str_subclass_cannot_forge_summary_or_reasoning():
    with pytest.raises(TypeError):
        default_model_for_context(_LyingContext("evil-imports"))
    with pytest.raises(TypeError):
        is_reasoning_model(_LyingModel("some-cheap-model"))
    # Even a subclass storing the honest text is refused: type is proof.
    with pytest.raises(TypeError):
        default_model_for_context(_LyingContext("summary"))


def test_lying_len_cannot_bypass_caps():
    with pytest.raises(TypeError):
        default_model_for_context(_LenLie("x" * 100_000))
    with pytest.raises(TypeError):
        is_reasoning_model(_LenLie("gpt-5-" + "x" * 100_000))
    with pytest.raises(ValueError):
        default_model_for_context("x" * 65)
    with pytest.raises(ValueError):
        is_reasoning_model("x" * 257)


def test_interior_space_and_mark_twins_refused_not_rerouted():
    for ctx in ("summ\u00a0ary", "summary\u0301", "summar\u00fd",
                "summ\u0101ry", "gen\u2003eral"):
        with pytest.raises(ValueError):
            default_model_for_context(ctx)
    for model in ("gpt-5\u00a0terra", "gpt 5", "gpt-5\u0301",
                  "gpt-\u01ce"):
        with pytest.raises(ValueError):
            is_reasoning_model(model)


def test_honest_padding_and_unknown_contexts_still_work():
    assert default_model_for_context(" summary ") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("\tgeneral\t") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("chat") == DEFAULT_CHAT_MODEL
    assert default_model_for_context(None) == DEFAULT_CHAT_MODEL
    assert default_model_for_context("") == DEFAULT_CHAT_MODEL
    # Pure non-Latin unknown label is a different context, not a twin.
    assert default_model_for_context("сводка") == DEFAULT_CHAT_MODEL
    assert is_reasoning_model(" gpt-5.6-terra ")
    assert not is_reasoning_model("")
    assert not is_reasoning_model(None)


def test_provider_prefixes_and_variant_suffixes():
    assert is_reasoning_model("openai/gpt-5.6-terra")
    assert is_reasoning_model("openai:gpt-5.6-terra")
    assert is_reasoning_model("gpt-5:free")
    assert is_reasoning_model("o3-mini")
    assert not is_reasoning_model("gpt-50")
    assert not is_reasoning_model("llama3:8b")
    assert not is_reasoning_model("text-embedding-3-small")
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5/")
    with pytest.raises(ValueError):
        is_reasoning_model("openai:")


def test_non_string_types_refused():
    for bad in (True, 5, b"summary", ["summary"]):
        with pytest.raises(TypeError):
            default_model_for_context(bad)
    for bad in (True, 5, b"gpt-5"):
        with pytest.raises(TypeError):
            is_reasoning_model(bad)
