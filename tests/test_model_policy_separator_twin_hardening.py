"""Separator-twin hardening for core/model_policy.py.

Math/modifier look-alikes of ASCII separators (minus U+2212, division
and fraction slashes, middle dot, bullet, modifier colon/macron) are
not Pd/Cf, so they passed _reject_dirty: "summary<minus>" silently
rerouted to the expensive chat model and "gpt-5<minus>" /
"openai<division-slash>gpt-5" silently lost reasoning handling.
They must be refused loudly.

Conversely, honest ASCII provider spellings were not recognised:
"openai\\gpt-5", "openai|gpt-5", "openai@gpt-5", "openai.gpt-5",
"gpt_5", "o3_mini", "gpt-5_terra" all silently lost reasoning
handling. Recognise them; "my-gpt-5" (hyphen is not a provider
separator) and "gpt-50" stay non-reasoning.
"""

import pytest

from core.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)

# Non-ASCII separator look-alikes: Sm operators, dot/bullet Po/So,
# modifier-letter colon/accent Lm and modifier-symbol Sk.
_LOOKALIKES = [
    "−",  # minus sign
    "∕",  # division slash
    "⁄",  # fraction slash
    "⧸",  # big solidus
    "⧵",  # reverse solidus operator
    "⧶",  # solidus with overbar
    "⧷",  # reverse solidus with horizontal stroke
    "∖",  # set minus
    "╱",  # box drawings diagonal
    "·",  # middle dot
    "•",  # bullet
    "‣",  # triangular bullet
    "∙",  # bullet operator
    "⋅",  # dot operator
    "·",  # greek ano teleia
    "・",  # katakana middle dot
    "◦",  # white bullet
    "ː",  # modifier letter triangular colon
    "˸",  # modifier letter raised colon
    "ˑ",  # modifier letter half triangular colon
    "ˉ",  # modifier letter macron
    "ˊ",  # modifier letter acute accent
    "ˋ",  # modifier letter grave accent
    "ˈ",  # modifier letter vertical line
    "ˌ",  # modifier letter low vertical line
    "ˆ",  # modifier letter circumflex accent
    "ˇ",  # caron
    "˗",  # modifier letter minus sign
    "˖",  # modifier letter plus sign
    "⁃",  # hyphen bullet
    "⁓",  # swung dash
    "‿",  # undertie (Pc twin of underscore)
    "«", "»", "【", "】",  # non-ASCII quote/bracket wrappers
    "。", "、", "،", "؛",  # non-ASCII sentence punctuation
]


@pytest.mark.parametrize("glyph", _LOOKALIKES)
def test_context_separator_lookalike_suffix_refused(glyph):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + glyph)


@pytest.mark.parametrize("glyph", _LOOKALIKES)
def test_model_separator_lookalike_suffix_refused(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + glyph)


@pytest.mark.parametrize("glyph", _LOOKALIKES)
def test_model_separator_lookalike_provider_refused(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("openai" + glyph + "gpt-5")


@pytest.mark.parametrize("model", [
    "openai\\gpt-5",
    "openai|gpt-5",
    "openai@gpt-5",
    "openai.gpt-5",
    "openai.gpt-5.6-terra",
    "gpt_5",
    "gpt_5-terra",
    "o3_mini",
    "gpt-5_terra",
    "openai_gpt-5",
    "openai_o3_mini",
])
def test_honest_ascii_provider_spellings_recognised(model):
    assert is_reasoning_model(model) is True


@pytest.mark.parametrize("model", [
    "my-gpt-5",
    "gpt-50",
    "gpt_50",
    "openai.gpt-50",
    "openai_gpt-50",
    "llama3:8b",
    "text-embedding-3-small",
    "модель-1",
])
def test_non_reasoning_spellings_stay_false(model):
    assert is_reasoning_model(model) is False


def test_honest_names_stay_legal():
    assert default_model_for_context("summary") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("общий") == DEFAULT_CHAT_MODEL
    assert is_reasoning_model("gpt-5.6-terra") is True
    assert is_reasoning_model("gpt-5.6-\U0001f680") is True
    assert is_reasoning_model("") is False
