"""Modifier-letter separator twins must not mint a parallel instance owner.

Probed 2026-12-16: FRACTAL_USER_ID="velan\\u02c8x" (U+02C8 MODIFIER
LETTER VERTICAL LINE) was accepted and attested while the honest
"velan|x"/"velan'x" it renders as are different identities. The whole
U+02C6..U+02CC accent row (circumflex/caron/vertical-line/macron/
acute/grave/low-vertical-line) plus U+02BA double prime and U+02EE
double apostrophe passed every registry consumer, although
model_policy/memory_doctor already refused the seven accents locally.
The fix lives in the central registries in core/text_utils.py so all
consumers inherit it; refusal, never canonicalisation.
"""
import pytest

from core.instance import (
    get_instance_user_id,
    require_instance_user_id,
    reset_instance_user_id,
)
from core.text_utils import (
    IDENTIFIER_PIPE_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
)

GLYPHS = "\u02c6\u02c7\u02c8\u02c9\u02ca\u02cb\u02cc\u02ba\u02ee"


@pytest.mark.parametrize("glyph", GLYPHS)
def test_instance_modifier_separator_twin_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan" + glyph + "x")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("glyph", GLYPHS)
def test_require_instance_user_id_refuses_twin(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan" + glyph + "x")
    with pytest.raises((RuntimeError, PermissionError)):
        require_instance_user_id("velan" + glyph + "x")


def test_modifier_twins_in_central_registries():
    # Vertical-line accents are pipe shapes; the rest are separator
    # accents / prime family. Pinning membership keeps every registry
    # consumer (authorship, provenance, gateway, ...) covered.
    assert set("\u02c8\u02cc") <= IDENTIFIER_PIPE_LOOKALIKES
    assert set("\u02c6\u02c7\u02c9\u02ca\u02cb\u02ba\u02ee") <= (
        IDENTIFIER_SEPARATOR_LOOKALIKES)


def test_instance_honest_separators_still_legal(monkeypatch):
    # Honest ASCII separators and the okina (honest orthography,
    # deliberately not claimed) stay legal.
    for honest in ("velan|x", "velan'x", "velan-x", "velan^x",
                   "hawai\u02bbi"):
        reset_instance_user_id()  # owner pinned per process; explicit seam
        monkeypatch.setenv("FRACTAL_USER_ID", honest)
        assert get_instance_user_id() == honest
