"""Box/block separator-twin hardening for model names.

model_policy refused the box diagonal U+2571 (╱) as a separator twin,
but the rest of its block passed: "summary─" (U+2500) silently rerouted
to the expensive chat model, "gpt-5─" / "openai│gpt-5" silently lost
reasoning handling, and memory_doctor attested "gpt-5─" as a clean
model name. Box Drawing (U+2500-257F), Block Elements (U+2580-259F)
and bracket/box pieces (U+23B4-23BD) are separator/bracket shapes,
never model/context spellings; honest names and emoji stay legal.
"""

import pytest

from core.llm import _clean_model_name
from core.memory_doctor import _is_clean_model_name
from core.model_policy import default_model_for_context, is_reasoning_model
from core.text_utils import MODEL_SEPARATOR_BOX_LOOKALIKES

_GLYPHS = sorted(MODEL_SEPARATOR_BOX_LOOKALIKES)


def test_registry_covers_box_block_and_bracket_pieces():
    assert len(_GLYPHS) == 0x23BD - 0x23B4 + 1 + 0x259F - 0x2500 + 1
    for ch in ("─", "│", "╲", "╳", "═", "║", "▁", "▔", "⎴", "⎵"):
        assert ch in MODEL_SEPARATOR_BOX_LOOKALIKES


@pytest.mark.parametrize("glyph", _GLYPHS)
def test_context_box_twin_suffix_refused(glyph):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + glyph)


@pytest.mark.parametrize("glyph", _GLYPHS)
def test_model_box_twin_suffix_refused(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + glyph)


@pytest.mark.parametrize("glyph", _GLYPHS)
def test_model_box_twin_provider_separator_refused(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("openai" + glyph + "gpt-5")


@pytest.mark.parametrize("glyph", _GLYPHS)
def test_memory_doctor_box_twin_not_clean(glyph):
    assert not _is_clean_model_name("gpt-5" + glyph)


@pytest.mark.parametrize("glyph", _GLYPHS)
def test_llm_env_model_box_twin_falls_back(glyph):
    assert _clean_model_name("gpt-5" + glyph) == ""


def test_honest_names_and_emoji_stay_legal():
    assert is_reasoning_model("gpt-5")
    assert is_reasoning_model("openai/gpt-5")
    assert default_model_for_context("summary")
    assert _is_clean_model_name("gpt-5")
    assert _clean_model_name("gpt-5") == "gpt-5"
    # Emoji (So outside the box/block ranges) stay legal by design.
    assert _is_clean_model_name("gpt-5\U0001F680")
    is_reasoning_model("gpt-5\U0001F680")
