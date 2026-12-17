"""Path/bracket/box separator twins in erasure_guard identities.

Probed 2026-12-16: _clean_id accepted lenticular-bracket, fraction-slash,
box/block and bracket-piece twins and even ASCII slash/brackets, while
erasure_dry_run._inert_id refuses exactly those spellings. The eraser
attested success on a twin partition the reporting surface calls inert.
Fix imports the canonical registries from text_utils. Honest ids
(uuid, Cyrillic, space, @, colon, pipe, emoji) stay legal.
"""
import pytest

from core import erasure_guard as eg
from core.text_utils import (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)


@pytest.mark.parametrize("ch", sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES))
def test_path_bracket_lookalike_refused(ch):
    with pytest.raises(ValueError):
        eg._clean_id(f"personal{ch}x", "group_id")


@pytest.mark.parametrize("ch", ["\u2500", "\u2502", "\u2588", "\u259f", "\u23b4", "\u23bd"])
def test_box_block_separator_refused(ch):
    with pytest.raises(ValueError):
        eg._clean_id(f"personal{ch}x", "group_id")


def test_box_registry_fully_refused():
    for ch in MODEL_SEPARATOR_BOX_LOOKALIKES:
        with pytest.raises(ValueError):
            eg._clean_id(f"personal{ch}x", "group_id")


@pytest.mark.parametrize("bad", ["personal/x", "personal\\x", "personal[x]", "personal]x"])
def test_ascii_path_bracket_refused(bad):
    with pytest.raises(ValueError):
        eg._clean_id(bad, "group_id")


@pytest.mark.parametrize("good", [
    "123e4567-e89b-12d3-a456-426614174000",
    "группа-один",
    "group one",
    "velan@example",
    "l3_profile:velan",
    "personal|x",
    "personal\U0001f9e0",
    "group_1.2+3",
])
def test_honest_ids_kept(good):
    assert eg._clean_id(good, "group_id") == good
