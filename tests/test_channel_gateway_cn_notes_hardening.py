"""Cn (unassigned) in channel text + ChannelSpec.notes mirror.

Probe 2026-12-17: unassigned codepoints (U+2065, U+FFF0, U+D7FF,
U+0378...) passed _text -- no glyph at all, a hidden-payload carrier
attesting a message nobody can read -- while every other free-text
surface refuses Cn/Co. ChannelSpec.notes checked only Cc/Cf/Cs, so
Zl/Zp forged a log line and blank/filler/private-use/unassigned
glyphs twinned the attested description returned by enable().
Visible glyphs (U+FFFD, U+1680 in free text, musical marks) stay
legal: judgement, pinned below.
"""
import pytest

from core.channel_gateway import CHANNELS, ChannelGateway, ChannelSpec

CN = ["\u2065", "\ufff0", "\ud7ff", "\u0378", "\u0530", "\u31ef",
      "\ufffe", "\U00010ffff"]


@pytest.mark.parametrize("glyph", CN)
def test_unassigned_refused_in_inbound_text(glyph):
    gw = ChannelGateway()
    with pytest.raises(ValueError):
        gw.receive("local_file", "alice", f"hi{glyph}there")
    with pytest.raises(ValueError):
        gw.receive("local_file", "alice", glyph * 3)


@pytest.mark.parametrize("glyph", CN + [
    "\u2028", "\u2029", "\u303f", "\ufffc", "\u034f", "\u115f",
    "\u2800", "\u3164", "\u1680", "\uf8ff", "\ue0100",
])
def test_notes_dirty_glyphs_refused(glyph):
    with pytest.raises(ValueError):
        ChannelSpec("x", "local", False, False, False, f"a{glyph}b")


def test_honest_text_and_notes_unchanged():
    gw = ChannelGateway()
    spec = gw.enable("telegram")
    assert spec.notes == CHANNELS["telegram"].notes
    for text in ["hello", "привет", "family 👨‍👩‍👧", "heart ❤️",
                 "a\u0301", "ogham\u1680space", "replacement \ufffd"]:
        assert gw.receive("local_file", "alice", text).text == text
    ok = ChannelSpec("x", "local", False, False, False,
                     "plain notes ❤️ with emoji")
    assert ok.notes.startswith("plain notes")
