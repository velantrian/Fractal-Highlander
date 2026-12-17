"""Blank-glyph twins must not mint parallel graph-quality breakdown types.

Glyphs that render as blank but are not whitespace (braille blank
U+2800, Hangul fillers U+115F/U+1160/U+3164/U+FFA0, Khmer inherent
U+17B4/U+17B5, combining grapheme joiner U+034F, object replacement
U+FFFC) carry So/Lo/Mn categories, so the category checks in
``_clean_label`` missed them: "Person" + U+2800 attested a second
breakdown type beside the honest one, a blank-only label attested a
type nobody can see, and "Unknown" + U+2800 slipped past the reserved
unlabeled-key check. Refuse, never fold onto the honest label.
"""

import pytest

from queries.quality_check import summarize_graph_quality

BLANK_GLYPHS = [
    "\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5",
    "\u2800", "\u3164", "\uffa0", "\ufffc",
]


def _summary(labels, cnt=5):
    return summarize_graph_quality(
        [{"labels": labels, "cnt": cnt}], [{"cnt": 1}])


@pytest.mark.parametrize("glyph", BLANK_GLYPHS)
def test_blank_glyph_suffix_twin_is_malformed(glyph):
    result = _summary(["Person" + glyph])
    assert result["node_breakdown"] == {}
    assert result["total_nodes"] == 0
    assert result["malformed_records"] == 1


@pytest.mark.parametrize("glyph", BLANK_GLYPHS)
def test_blank_glyph_prefix_and_infix_twins_are_malformed(glyph):
    for label in (glyph + "Person", "Per" + glyph + "son"):
        result = _summary([label])
        assert result["node_breakdown"] == {}, repr(label)
        assert result["malformed_records"] == 1, repr(label)


@pytest.mark.parametrize("glyph", BLANK_GLYPHS)
def test_blank_only_label_attests_nothing(glyph):
    result = _summary([glyph])
    assert result["node_breakdown"] == {}
    assert result["total_nodes"] == 0
    assert result["malformed_records"] == 1


@pytest.mark.parametrize("glyph", BLANK_GLYPHS)
def test_reserved_unknown_cannot_be_smuggled_with_blank_glyph(glyph):
    result = _summary(["Unknown" + glyph])
    assert result["node_breakdown"] == {}
    assert result["malformed_records"] == 1


def test_dirty_second_label_poisons_whole_row():
    result = _summary(["Person", "Person\u2800"])
    assert result["node_breakdown"] == {}
    assert result["malformed_records"] == 1


def test_twin_does_not_split_honest_population():
    result = summarize_graph_quality(
        [{"labels": ["Person"], "cnt": 5},
         {"labels": ["Person\u2800"], "cnt": 7}],
        [{"cnt": 1}])
    assert result["node_breakdown"] == {"Person": 5}
    assert result["total_nodes"] == 5
    assert result["malformed_records"] == 1


def test_honest_labels_still_attested():
    for labels, key in (
        (["Person"], "Person"),
        (["Person", "Agent"], "Agent+Person"),
        (["Узел"], "Узел"),
        ([], "Unknown"),
    ):
        result = _summary(labels)
        assert result["node_breakdown"] == {key: 5}, labels
        assert result["malformed_records"] == 0, labels
