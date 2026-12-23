"""Prompt boundary: blank/null/filler glyphs outside Cf must not hide.

Egyptian full/half blank (U+13441/U+13442, Lo), the Egyptian mirror and
damaged modifiers (U+13440, U+13447-U+13455, Mn), Khitan small script
filler (U+16FE4, Mn) and musical null notehead (U+1D159, So) render as
nothing or as empty space, yet escaped the _ESCAPED_RE set: a field of
only blanks attested a user request nobody can read, and "velan<blank>
memory" rendered as a twin of the plain text inside memory data.
Escaping is render-only: json.loads returns the identical data, and
visible neighbours (Egyptian lost sign, real noteheads, hieroglyphs)
stay raw.
"""
import json

import pytest

from core.prompt_boundary import (
    build_memory_user_content,
    build_summary_user_content,
)
from tests.support.egyptian import LOST_SIGN

BLANKS = (
    "\U00013440"          # Egyptian mirror horizontally (Mn)
    "\U00013441"          # Egyptian full blank (Lo)
    "\U00013442"          # Egyptian half blank (Lo)
    + "".join(chr(cp) for cp in range(0x13447, 0x13456))  # damaged modifiers
    + "\U00016fe4"        # Khitan small script filler (Mn)
    + "\U0001d159"        # musical null notehead (So)
)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


@pytest.mark.parametrize("ch", list(BLANKS))
def test_blank_glyph_escaped_round_trip(ch):
    memory = "velan" + ch + "memory"
    rendered = build_memory_user_content("hi", memory)
    assert ch not in rendered, hex(ord(ch))
    assert _payload(rendered)["memory_context"] == memory


@pytest.mark.parametrize("ch", list(BLANKS))
def test_blank_only_user_message_refused(ch):
    with pytest.raises(ValueError, match="visible"):
        build_memory_user_content(ch * 3)


@pytest.mark.parametrize("ch", list(BLANKS))
def test_blank_only_memory_not_attested(ch):
    rendered = build_memory_user_content("hi", ch * 3)
    assert "memory_context" not in _payload(rendered)


def test_blank_only_transcript_refused():
    with pytest.raises(ValueError, match="visible"):
        build_summary_user_content("\U00013441\U0001d159\U00016fe4")


def test_visible_neighbours_stay_raw():
    # Lost sign, a real notehead and a real hieroglyph are readable
    # content: escaping them would be noise, refusing them data loss.
    memory = f"a{LOST_SIGN}\U0001d158\U00013000b"
    rendered = build_memory_user_content("hi", memory)
    for ch in memory[1:-1]:
        assert ch in rendered, hex(ord(ch))
    assert _payload(rendered)["memory_context"] == memory
    assert _payload(build_memory_user_content(LOST_SIGN))[
        "current_user_request"] == LOST_SIGN
