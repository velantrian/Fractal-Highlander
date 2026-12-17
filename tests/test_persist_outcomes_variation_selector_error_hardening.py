"""Variation-selector error twins in persist_outcomes.

_clean_error stripped only stray U+FE0E/U+FE0F, so VS1-VS14
(U+FE00-U+FE0D) and VS17-VS256 (U+E0100-U+E01EF) survived in the
echoed error: "disk full"+U+FE00 rendered identically to the honest
error yet compared different (probed 2026-12-17: 254/256 glyphs).
_clean_id already refused every variation selector. Only the
text/emoji presentation selectors after a symbol base stay legal.
"""
import pytest

from core import persist_outcomes as p

ALL_VS = [chr(cp) for cp in range(0xFE00, 0xFE10)] + [
    chr(cp) for cp in range(0xE0100, 0xE01F0)]


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


def test_every_variation_selector_stripped_from_error():
    for glyph in ALL_VS:
        assert p._clean_error(f"disk full{glyph}") == "disk full"


@pytest.mark.parametrize("glyph", ["\ufe00", "\ufe0d", "\U000e0100",
                                   "\U000e01ef"])
def test_vs_error_twin_not_stored_or_echoed(glyph):
    pid = p.new_persist_id("chat")
    assert p.record(pid, {"status": "failed",
                          "error": f"disk full{glyph}"}, user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == "disk full"


@pytest.mark.parametrize("glyph", ["\ufe00", "\ufe0f", "\U000e0100"])
def test_vs_only_error_and_vs_ids_refused(glyph):
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "failed", "error": glyph},
                        user_id="owner")
    assert not p.record(f"chat:abc{glyph}", {"status": "persisted"},
                        user_id="owner")
    assert not p.record(pid, {"status": "persisted"},
                        user_id=f"owner{glyph}")


def test_presentation_selector_after_symbol_kept():
    # ❤︎/❤️ keep U+FE0E/U+FE0F after an So base; a selector after a
    # letter is stray and goes, visible accents stay.
    assert p._clean_error("disk \u2764\ufe0e full") == "disk \u2764\ufe0e full"
    assert p._clean_error("disk \u2764\ufe0f full") == "disk \u2764\ufe0f full"
    assert p._clean_error("café failed\ufe00") == "café failed"
