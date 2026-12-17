"""Invisible/blank-glyph twins in queries/dedupe identity cleaning.

A private-use or blank-rendering suffix minted a visually identical
group_id that hid real duplicates in a parallel namespace, a twin
uuid attested as its own episode, and "unknown"+blank smuggled the
synthetic group past its exclusion.
"""
import pytest

from queries.dedupe import _clean_id, duplicate_groups, mark_duplicate

BLANKS = ["\ue000", "\u2800", "\u3164", "\ufffc", "\u115f", "\u1160",
          "\u034f", "\u17b4", "\uffa0"]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_suffix_id_refused(blank):
    assert _clean_id("g1" + blank) is None
    assert _clean_id(blank) is None


@pytest.mark.parametrize("blank", BLANKS)
def test_unknown_blank_twin_stays_excluded(blank):
    eps = [{"uuid": "a1", "group_id": "unknown" + blank, "text": "hello"},
           {"uuid": "a2", "group_id": "unknown" + blank, "text": "hello"}]
    assert duplicate_groups(eps) == []


def test_twin_group_no_longer_hides_or_invents():
    eps = [{"uuid": "a1", "group_id": "g1", "text": "hello"},
           {"uuid": "a2", "group_id": "g1\ue000", "text": "hello"}]
    assert duplicate_groups(eps) == []


def test_punctuation_only_id_refused():
    assert _clean_id("---") is None
    assert _clean_id("\u0301") is None


def test_honest_ids_kept():
    assert _clean_id("g1") == "g1"
    assert _clean_id("Велан-1") == "Велан-1"
    assert _clean_id("\U0001f3d4-group") is not None  # emoji, no VS16


@pytest.mark.asyncio
async def test_mark_duplicate_refuses_blank_twin():
    class Driver:
        async def execute_query(self, *a, **k):  # pragma: no cover
            raise AssertionError("must not reach driver")
    with pytest.raises(ValueError):
        await mark_duplicate(Driver(), "a1\ue000", "a2")
