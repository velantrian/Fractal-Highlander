"""Blank-glyph / private-use twins must not mint parallel provenance.

core/provenance._has_invisible covered only Cc/Cf/Cs, so "velan"+U+2800
(braille blank), Hangul fillers, U+FFFC and private-use U+E000 attested
a second, visually identical agent/source -- and a blank-only agent
attested an author nobody can see. Sibling modules already refuse the
same set; provenance is the identity root, so it must too.
"""
import pytest

from core.provenance import build_provenance_record, provenance_id

BLANKS = ["\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5",
          "\u2800", "\u3164", "\uffa0", "\ufffc", "\ue000", "\uf8ff"]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_twin_agent_refused(blank):
    with pytest.raises(ValueError):
        provenance_id(kind="derived", source_ids=["s1"],
                      activity="act", agent="velan" + blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_twin_source_and_activity_refused(blank):
    with pytest.raises(ValueError):
        provenance_id(kind="derived", source_ids=["s1" + blank],
                      activity="act")
    with pytest.raises(ValueError):
        provenance_id(kind="derived", source_ids=["s1"],
                      activity="act" + blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_only_agent_refused(blank):
    with pytest.raises(ValueError):
        build_provenance_record(kind="derived", source_ids=["s1"],
                                activity="act", agent=blank)


def test_honest_provenance_unchanged():
    first = provenance_id(kind="derived", source_ids=["s1", "s2"],
                          activity="synthesis", agent="velan")
    second = provenance_id(kind="derived", source_ids=["s2", "s1"],
                           activity="synthesis", agent="velan")
    assert first == second and first.startswith("prov:derived:")
    # Cyrillic label and emoji-bearing label stay legitimate.
    assert provenance_id(kind="derived", source_ids=["s1"],
                         activity="синтез", agent="Велан")
