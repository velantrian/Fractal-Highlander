"""Invisible/blank twins in search_strategies (2026-12-15 cycle).

Blank glyphs outside category C (braille blank U+2800, Hangul fillers,
object replacement U+FFFC) passed _clean_group_id, so "personal"+blank
minted a parallel namespace rendering as the honest one; punctuation-
only ids attested a phantom namespace; _one_line printed private-use
(Co) / noncharacter (Cn) / U+FFFC raw, so an invisible-only id rendered
as content instead of "?"; _edge_identity did not fold blank/Co/Cn
suffixes, so one edge returned twice under twin uuids inflated the
reported relationship count.
"""
import pytest

from queries import search_strategies as ss

BLANKS = ["\u2800", "\u115f", "\u1160", "\u17b4", "\u17b5",
          "\ufffc", "\u034f", "\u3164", "\uffa0", "\ue000", "\ufdd0"]


@pytest.mark.parametrize("blank", BLANKS)
def test_group_id_blank_suffix_refused(blank):
    assert ss._clean_group_id("personal" + blank) is None
    assert ss._clean_group_id(blank + "personal") is None
    assert ss._clean_group_id("per" + blank + "sonal") is None


@pytest.mark.parametrize("blank", BLANKS)
def test_one_line_never_renders_invisible(blank):
    assert ss._one_line(blank) == "?"
    assert blank not in ss._one_line("uuid" + blank)
    assert ss._one_line("a" + blank + "b") == "a b"


@pytest.mark.parametrize("phantom", ["///", "...", "---", "___", "***"])
def test_punctuation_only_group_id_refused(phantom):
    assert ss._clean_group_id(phantom) is None


def test_honest_group_ids_still_pass():
    for good in ["personal", "project-1", "знания", "group_42"]:
        assert ss._clean_group_id(good) == good


class _Edge:
    def __init__(self, uuid, group_id="personal"):
        self.uuid = uuid
        self.group_id = group_id
        self.invalid_at = None
        self.expired_at = None
        self.valid_at = None


@pytest.mark.parametrize("blank", BLANKS)
def test_twin_uuid_counts_once(blank):
    edges = ss._current_edges([_Edge("u1"), _Edge("u1" + blank)],
                              ["personal"])
    assert len(edges) == 1


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_group_edge_not_current(blank):
    edges = ss._current_edges([_Edge("u1", "personal" + blank)],
                              ["personal"])
    assert edges == []
