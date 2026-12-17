"""Path/bracket/box/colon twins must not mint twin task categories.

The category is logged as ``name=count`` and split from the identifier
suffix on ASCII ``:`` only, so a colon twin (U+2236 etc.) kept the
secret suffix inside the logged category, and path/bracket/box
look-alikes minted categories rendering as ``verify/admin`` /
``[verify]`` while every identity surface refuses those glyphs.
"""
import pytest

from core.task_registry import _category, _clean_label
from core.text_utils import (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)


@pytest.mark.parametrize(
    "twin", sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES | MODEL_SEPARATOR_BOX_LOOKALIKES)
)
def test_path_bracket_box_twin_degrades(twin):
    assert _clean_label(f"verify{twin}admin") == "verify_admin"


@pytest.mark.parametrize("char", ["/", "\\", "[", "]"])
def test_ascii_path_bracket_degrades(char):
    assert _clean_label(f"verify{char}admin") == "verify_admin"


@pytest.mark.parametrize("twin", ["\u2236", "\ua789", "\u02f8", "\u0589"])
def test_colon_twin_cannot_keep_id_suffix_in_category(twin):
    # Renders as "verify:secret-id" but the ASCII split never fires,
    # so the suffix would be logged as part of the category.
    assert _clean_label(f"verify{twin}secret-id") == "verify_secret-id"


def test_honest_names_stay():
    assert _clean_label("answer-verify") == "answer-verify"
    assert _clean_label("upload:job-1") == "upload:job-1"
    assert _clean_label("chat-persist:user@example.com") == (
        "chat-persist:user@example.com"
    )
    assert _clean_label("проверка") == "проверка"
    assert _clean_label("café") == "café"
