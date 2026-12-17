"""Invisible-twin hardening for core/model_policy.py.

Blank glyphs (braille blank, Hangul fillers, object replacement),
private-use (Co) and noncharacter (Cn) codepoints passed _reject_dirty,
so "summary<invisible>" silently rerouted to the expensive chat model
and "gpt-5<invisible>" silently lost reasoning handling. They must be
refused loudly; honest names, emoji and Cyrillic stay legal.
"""

import pytest

from core.model_policy import (
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)

_INVISIBLE = ["\u115f", "\u1160", "\u2800", "\u3164", "\uffa0", "\ufffc",
              "\ue000", "\ufdd0"]


@pytest.mark.parametrize("glyph", _INVISIBLE)
def test_context_invisible_suffix_refused(glyph):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + glyph)


@pytest.mark.parametrize("glyph", _INVISIBLE)
def test_model_invisible_suffix_refused(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + glyph)


@pytest.mark.parametrize("glyph", _INVISIBLE)
def test_invisible_only_refused(glyph):
    with pytest.raises(ValueError):
        default_model_for_context(glyph)
    with pytest.raises(ValueError):
        is_reasoning_model(glyph)


def test_honest_values_still_work():
    assert default_model_for_context("summary") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("общий") != DEFAULT_SUMMARY_MODEL
    assert is_reasoning_model("gpt-5.6-terra") is True
    assert is_reasoning_model("gpt-5.6-\U0001f680") is True
    assert is_reasoning_model("модель-1") is False
    assert is_reasoning_model("") is False
