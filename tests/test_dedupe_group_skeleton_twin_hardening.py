"""queries.dedupe grouped by exact group_id while dedupe_review
groups by the central identity skeleton: twin scopes ("log1"/
"logl", "ace"/Cyrillic "асе") hid real duplicates here, and the
local uuid fold missed same-script twins so "ep1"/"epl"
manufactured a self-duplicate (2026-12-16 probe). Grouping now
folds indistinguishable glyphs via the central skeleton tables;
case still separates namespaces (pinned judgement), stored ids
stay verbatim.
"""
import pytest

from queries.dedupe import _require_group_id, duplicate_groups

TEXT = "one honest episode body"


def _row(uid, group, text=TEXT):
    return {"uuid": uid, "group_id": group, "text": text}


@pytest.mark.parametrize("g1,g2", [
    ("log1", "logl"),
    ("dataO", "data0"),
    ("ace", "асе"),          # Latin vs Cyrillic look-alikes
    ("ao", "αο"),            # Latin vs Greek look-alikes
])
def test_twin_group_scope_does_not_hide_duplicate(g1, g2):
    groups = duplicate_groups([_row("ep-a", g1), _row("ep-b", g2)])
    assert len(groups) == 1
    assert len(groups[0]) == 2
    # Exact spellings retained: mutation stays spelling-exact.
    assert {row["group_id"] for row in groups[0]} == {g1, g2}


@pytest.mark.parametrize("u1,u2", [
    ("ep1", "epl"),
    ("ep1", "epI"),
    ("epO", "ep0"),
    ("Ep-A", "ep-a"),
    ("ace1", "асе1"),
])
def test_twin_uuid_is_not_its_own_duplicate(u1, u2):
    assert duplicate_groups([_row(u1, "personal"),
                             _row(u2, "personal")]) == []


@pytest.mark.parametrize("group", ["unknown", "UNKNOWN", "unkn0wn"])
def test_unknown_and_its_skeleton_twin_stay_excluded(group):
    assert duplicate_groups([_row("ep-a", group),
                             _row("ep-b", group)]) == []
    with pytest.raises(ValueError):
        _require_group_id(group)


def test_controls_stay_honest():
    # Distinct scopes/bodies are not duplicates; case separates.
    assert duplicate_groups([_row("ep-a", "personal"),
                             _row("ep-b", "work")]) == []
    assert duplicate_groups([_row("ep-a", "Personal"),
                             _row("ep-b", "personal")]) == []
    assert duplicate_groups([_row("ep-a", "personal"),
                             _row("ep-b", "personal", "other body")]) == []
    # S/5 stays distinct (central skeleton judgement), honest dup found.
    assert len(duplicate_groups([_row("eps5", "personal"),
                                 _row("ep55", "personal")])) == 1
    assert len(duplicate_groups([_row("ep-a", "personal"),
                                 _row("ep-b", "personal")])) == 1
    assert _require_group_id("personal") == "personal"
