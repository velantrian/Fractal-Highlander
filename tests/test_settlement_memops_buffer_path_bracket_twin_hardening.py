"""Path/bracket twins on settlement + memory_ops + conversation_buffer ids.

Erasure/authorship/ingest/read_receipts/late_writes refuse ASCII / \\ []
and the central IDENTIFIER_PATH_BRACKET_LOOKALIKES registry for the same
group/user ids. These three surfaces accepted all 58 look-alikes plus the
ASCII spellings: "personal<U+2044>x" minted a settlement key/group,
memory_ops user/group and conversation-buffer partition rendering as
"personal/x", and U+3010/U+3011 forged "[personal]" — a twin partition
the erasure surface calls inert, so settling/erasing the real id never
touches it.
"""
import pytest

from core.conversation_buffer import _clean_id as buffer_clean
from core.memory_ops import _clean_id as memops_clean
from core.settlement import _clean_id as settlement_clean
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)
ASCII_PATH = ["personal/x", "personal\\x", "[personal]", "personal]",
              "personal[", "/personal", "personal/"]


def _memops(value):
    try:
        return memops_clean(value, "user_id")
    except ValueError:
        return None


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_settlement_refuses_lookalike(glyph):
    assert settlement_clean("personal" + glyph + "x", 256) is None


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_buffer_refuses_lookalike(glyph):
    assert buffer_clean("personal" + glyph + "x") is None


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_memops_refuses_lookalike(glyph):
    assert _memops("personal" + glyph + "x") is None


@pytest.mark.parametrize("value", ASCII_PATH)
def test_ascii_path_bracket_refused_everywhere(value):
    assert settlement_clean(value, 256) is None
    assert buffer_clean(value) is None
    assert _memops(value) is None


@pytest.mark.parametrize("value", [
    "owner@home", "велан", "org.model-v2", "a|b", "café",
    "(owner)", "«owner»", "$100", "chat:0123abcd", "velan smith",
    "user-1", "personal",
])
def test_honest_ids_stay_legal(value):
    # settlement ids are compact (no spaces) by design; the other two
    # surfaces historically accept a single internal space.
    if " " not in value:
        assert settlement_clean(value, 256) == value
    assert buffer_clean(value) == value
    assert _memops(value) == value
