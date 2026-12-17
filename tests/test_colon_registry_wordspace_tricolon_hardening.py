"""Colon-registry second sweep: wordspace/tricolon/word-divider twins.

Probed 2026-12-16 (full-Unicode scan of the instance owner guard,
then spot-checked on access_gate/verifier/embeddings): the central
IDENTIFIER_COLON_LOOKALIKES registry refused the Ethiopic colon and
preface colon (U+1365/U+1366) but accepted their sibling U+1361
ETHIOPIC WORDSPACE -- the same two-vertical-dots glyph -- beside
honest "velan:x", and likewise accepted 17 more colon/delimiter
spellings on every registry consumer: vertical four dots U+205E
("::" shape), two-dots-over-one / one-over-two U+2E2A/U+2E2B and
their Avestan row U+10B3A-U+10B3D (tricolon shapes, cf. included
U+205D), Mongolian four dots U+1805 and Syriac end of paragraph
U+0700 (four-dot siblings of the included Mongolian/Syriac colons),
Manichaean two dots U+10AF5, Old Uyghur two/four dots
U+10F88/U+10F89, the Ugaritic/Old Persian/Old Assyrian word
dividers U+1039F/U+103D0/U+12470 (the delimiter role itself), and
cuneiform diagonal tricolon/quadcolon U+12473/U+12474 completing
the included U+12471/U+12472 pair. Each minted a parallel
owner/recipient/model identity rendering as the honest colon id.
The fix is the central registry only, so all consumers inherit it;
honest ASCII ":" and visibly distinct punctuation (Ethiopic full
stop U+1362, colon-equals U+2254, colon sign U+20A1) stay legal.
"""
import os

import pytest

from core import access_gate, embeddings, verifier
from core.instance import get_instance_user_id
from core.text_utils import IDENTIFIER_COLON_LOOKALIKES

NEW_TWINS = (
    "\u1361\u205e\u2e2a\u2e2b\u1805\u0700"
    "\U00010af5\U00010f88\U00010f89\U0001039f\U000103d0\U00012470"
    "\U00010b3a\U00010b3b\U00010b3c\U00010b3d"
    "\U00012473\U00012474"
)


def test_new_twins_registered():
    assert len(NEW_TWINS) == 18
    assert set(NEW_TWINS) <= IDENTIFIER_COLON_LOOKALIKES


@pytest.mark.parametrize("twin", NEW_TWINS)
def test_instance_owner_refuses_twin(twin, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{twin}x")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    monkeypatch.setenv("FRACTAL_USER_ID", f"123{twin}456")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("twin", NEW_TWINS)
def test_shared_guards_refuse_twin(twin):
    for value in (f"velan{twin}x", f"123{twin}456"):
        with pytest.raises(ValueError):
            access_gate.validate_plain_id(value, "id")
        assert verifier._plain_id(value) is False
        assert embeddings._inert(value) is False


def test_honest_and_distinct_punctuation_stay_legal(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan:x")
    assert get_instance_user_id() == "velan:x"
    for value in ("velan:x", "velan\u1362x", "velan\u2254x",
                  "velan\u20a1x", "велан"):
        assert access_gate.validate_plain_id(value, "id") == value
        assert verifier._plain_id(value) is True
