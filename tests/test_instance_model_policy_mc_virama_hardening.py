"""Instance owner and model policy must refuse Mc-virama twins.

Mc-class viramas (and musical combining stems) render as nothing after a
base letter, unlike visible Mc vowel signs. Before this hardening
"velan"+U+A9C0 minted a parallel owner partition rendering identically
to "velan", "summary"+U+A9C0 silently rerouted to the expensive chat
model, and "gpt-5"+U+A9C0 silently lost reasoning handling.
"""
import pytest

from core.instance import get_instance_user_id, require_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model

_TWIN_GLYPHS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_instance_owner_virama_twin_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan" + glyph)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_instance_owner_virama_inside_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "ve" + glyph + "lan")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_model_context_virama_twin_refused_not_rerouted(glyph):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + glyph)


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_reasoning_model_virama_twin_refused_not_downgraded(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + glyph)


def test_honest_values_still_work(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    assert require_instance_user_id("velan") == "velan"
    assert default_model_for_context("summary") == "gpt-5.6-luna"
    assert is_reasoning_model("gpt-5.6-terra") is True


def test_visible_mc_vowel_sign_stays_legitimate(monkeypatch):
    # Devanagari vowel sign U+093E is a visible Mc, not an invisible twin.
    monkeypatch.setenv("FRACTAL_USER_ID", "velan\u093e")
    assert get_instance_user_id() == "velan\u093e"
