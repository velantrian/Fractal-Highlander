"""Instance owner and model policy must refuse Egyptian-blank twins.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) render as nothing, but neither module's local
invisible set had them (centre core.text_utils and the cue modules were
fixed earlier): "velan"+U+13441 minted a parallel owner partition
rendering identically to "velan", a blank-only U+13441 attested an owner
nobody can read back, "summary"+U+13441 silently rerouted to the
expensive chat model, and "gpt-5"+U+1D159 silently lost reasoning
handling. Egyptian lost signs (U+13443-U+13446) and the real notehead
(U+1D158) are visible and stay legal.
"""
import pytest

from core.instance import get_instance_user_id, require_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model
from tests.support.egyptian import LOST_SIGN

_BLANK_GLYPHS = ["\U00013441", "\U00013442", "\U0001d159"]


@pytest.mark.parametrize("glyph", _BLANK_GLYPHS)
def test_instance_owner_blank_twin_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan" + glyph)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", _BLANK_GLYPHS)
def test_instance_owner_blank_inside_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "ve" + glyph + "lan")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", _BLANK_GLYPHS)
def test_instance_owner_blank_only_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", glyph)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", _BLANK_GLYPHS)
def test_model_context_blank_twin_refused_not_rerouted(glyph):
    with pytest.raises(ValueError):
        default_model_for_context("summary" + glyph)


@pytest.mark.parametrize("glyph", _BLANK_GLYPHS)
def test_reasoning_model_blank_twin_refused_not_downgraded(glyph):
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + glyph)


def test_honest_values_still_work(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    assert require_instance_user_id("velan") == "velan"
    assert default_model_for_context("summary") == "gpt-5.6-luna"
    assert is_reasoning_model("gpt-5.6-terra") is True


def test_visible_egyptian_lost_sign_stays_legitimate(monkeypatch):
    # U+13443 is a visible lost sign, not a blank twin.
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{LOST_SIGN}")
    assert get_instance_user_id() == f"velan{LOST_SIGN}"
