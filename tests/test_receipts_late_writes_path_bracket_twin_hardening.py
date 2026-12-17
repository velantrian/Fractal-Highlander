"""Path/bracket look-alike twins on read_receipts + late_writes (2026-12-16).

Erasure/authorship/ingest refuse ASCII /\\[] and the central
IDENTIFIER_PATH_BRACKET_LOOKALIKES registry for group/user ids, but
read_receipts._clean_id and late_writes._require_id accepted all 58
look-alikes plus ASCII: "personal<U+2044>x" minted a receipt owner /
late-write group rendering as a partition escape ("personal/x"),
U+3010/U+3011 forged a "[personal]" header, and a hold/receipt recorded
under the twin never matched the real group (fail-open).
"""
import pytest

from core import late_writes as lw
from core import read_receipts as rr
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

GLYPHS = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)


@pytest.mark.parametrize("glyph", GLYPHS)
def test_read_receipts_refuses_lookalike(glyph):
    assert rr._clean_id("personal" + glyph + "x") is None


@pytest.mark.parametrize("glyph", GLYPHS)
def test_late_writes_refuses_lookalike(glyph):
    with pytest.raises(ValueError):
        lw._require_id("personal" + glyph + "x", "group_id")


@pytest.mark.parametrize("bad", ["personal/x", "personal\\x", "[personal]",
                                 "personal]", "[personal"])
def test_ascii_path_brackets_refused(bad):
    assert rr._clean_id(bad) is None
    with pytest.raises(ValueError):
        lw._require_id(bad, "group_id")


@pytest.mark.parametrize("good", ["owner@home", "велан", "org.model-v2",
                                  "a|b", "user-1", "café", "(owner)",
                                  "«owner»", "$100", "chat:0123abcd"])
def test_honest_ids_stay_legal(good):
    assert rr._clean_id(good) == good
    assert lw._require_id(good, "group_id") == good
