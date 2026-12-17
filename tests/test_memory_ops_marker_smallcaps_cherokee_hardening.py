"""Small-caps / Cherokee trust-marker evasions (probed 2026-12-16 20:28).

_canon_marker folded Cyrillic/Greek/Armenian/Coptic twins but not
small-caps (ᴄʜᴀᴛ_ᴛᴜʀɴ) or Cherokee lookalikes (ᏟᎻᎪᎢ), so a
chat-derived episode respelled that way evaded chat classification
and could mint correction authority. Marker-only fold; honest
non-chat markers stay verbatim.
"""
import pytest
from core.memory_ops import _canon_marker

@pytest.mark.parametrize("raw,want", [
    ("ᴄʜᴀᴛ_ᴛᴜʀɴ","chat_turn"),("ᴄʜᴀᴛ","chat"),
    ("ᴄʜᴀᴛ_ꜱᴜᴍᴍᴀʀʏ","chat_summary"),("ᴄʜᴀᴛ_ʟᴏɢ","chat_log"),
    ("ᏟᎻᎪᎢ_ᎢᏬᏒᏁ","chat_turn"),("ᏟᎻᎪᎢ","chat"),
    ("knowledge","knowledge"),("ᴋɴᴏᴡʟᴇᴅɢᴇ","knowledge"),
])
def test_marker_smallcaps_cherokee(raw,want):
    assert _canon_marker(raw)==want
