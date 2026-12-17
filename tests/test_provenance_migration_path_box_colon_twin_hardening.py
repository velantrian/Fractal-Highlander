"""Path/bracket/box/colon twins must not mint migration verdicts.

_clean_label(identifier=True) refused invisibles and mixed script but
kept every central path/bracket, separator-box and colon look-alike:
"ep<U+2044>1" planned READY and "p<U+2236>1" as an existing
provenance_id was falsely ALREADY_MIGRATED, while provenance.py refuses
the same glyphs in source ids. ASCII / \\ [] did the same.
"""

import pytest

from core.provenance_migration import _clean_label, plan_legacy_artifact
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

BASE = {
    "uuid": "ep1",
    "episode_kind": "chat_summary",
    "summarized_turns": ["t1"],
    "content": "x",
}

TWINS = sorted(
    IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
)


@pytest.mark.parametrize("glyph", TWINS)
def test_twin_uuid_is_not_ready(glyph):
    plan = plan_legacy_artifact({**BASE, "uuid": "ep" + glyph + "1"})
    assert plan["status"] == "BLOCKED_INVALID_UUID"


@pytest.mark.parametrize("glyph", TWINS)
def test_twin_existing_provenance_is_not_already_migrated(glyph):
    plan = plan_legacy_artifact(
        {**BASE, "provenance_id": "p" + glyph + "1"})
    assert plan["status"] == "BLOCKED_INVALID_PROVENANCE"


@pytest.mark.parametrize("bad", ["ep/1", "ep\\1", "[ep1]", "ep]1"])
def test_ascii_path_bracket_uuid_refused(bad):
    assert _clean_label(bad, identifier=True) is None
    assert plan_legacy_artifact({**BASE, "uuid": bad})["status"] == \
        "BLOCKED_INVALID_UUID"


@pytest.mark.parametrize("good", [
    "ep1", "chat:0123abcd", "user@example.com", "org.model-v2",
    "a|b", "café", "велан", "(owner)", "«owner»", "$100",
    "prov:chat_summary:abc123",
])
def test_honest_identifiers_stay_legal(good):
    assert _clean_label(good, identifier=True) == good


def test_honest_record_still_ready():
    assert plan_legacy_artifact(dict(BASE))["status"] == "READY"
