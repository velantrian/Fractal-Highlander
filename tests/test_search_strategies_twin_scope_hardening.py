"""search_strategies twin identity/scope hardening (2026-12-16).

Edge-uuid dedupe folded only separator classes + basic Cyrillic
after casefold, so same-script l/I/1 and O/0, palochka, rare glyphs
whose casefold partner is unlisted, Greek upsilon and non-ASCII
decimal digits counted one stored edge as two relationships.
Canonical/post-filter scope dedupe was exact-match, so
"personal" beside "persona1" (or a pure Coptic / Nd-digit / box
respelling) attested as two namespaces in one search. The fix
routes both through the central identity skeleton
(core.access_gate._identity_key, as context_builder/dedupe do)
plus Nd-digit and box-separator folds; stored ids stay verbatim
and matching stays exact.
"""
from types import SimpleNamespace

import pytest

import queries.search_strategies as ss


def _edge(uuid="e1", group="personal"):
    return SimpleNamespace(
        uuid=uuid, group_id=group, invalid_at=None, expired_at=None,
        valid_at=None, deleted=False, erasure_quarantined=False,
        erasure_quarantine=None, attributes={},
        source_node_uuid="a", target_node_uuid="b",
        relationship_type="REL")


@pytest.mark.parametrize("a,b", [
    ("epO", "ep0"), ("epl", "ep1"), ("epI", "ep1"),
    ("ace", "\u2c81\u2ca5\u2c89"),   # Coptic pure-script ace
    ("S", "\u054f"),                 # Armenian capital TI -> S
    ("B", "\u2c82"),                 # Coptic capital -> B
    ("l1", "\u04cf1"),               # palochka small
    ("I1", "\u04c01"),               # palochka capital
    ("ep1", "ep\u0661"),             # Arabic-Indic digit one
    ("u1", "\u03c51"),               # Greek upsilon -> u
])
def test_twin_edge_uuids_count_once(a, b):
    assert ss._edge_identity(_edge(a)) == ss._edge_identity(_edge(b))
    assert len(ss._current_edges([_edge(a), _edge(b)], ["personal"])) == 1


@pytest.mark.parametrize("g1,g2", [
    ("personal", "persona1"),
    ("ace", "\u2c81\u2ca5\u2c89"),
    ("ep1", "ep\u0661"),
    ("personal-x", "personal\u2500x"),
])
def test_twin_group_ids_in_one_scope_refused(g1, g2):
    with pytest.raises(ValueError):
        ss._current_edges([_edge("e1", g1), _edge("e2", g2)], [g1, g2])


def test_canonical_twin_group_ids_refused(monkeypatch):
    memory = SimpleNamespace(
        personal_group_id="personal", project_group_id="persona1",
        knowledge_group_id="knowledge", experience_group_id="experience")
    monkeypatch.setattr(ss, "get_config",
                        lambda: SimpleNamespace(memory=memory))
    with pytest.raises(ValueError):
        ss._canonical_group_ids()


def test_honest_distinct_ids_stay_distinct():
    # Multi-glyph rn/m and S/5 stay distinct (standing judgement);
    # an exact repeat of one scope id is still the same scope.
    assert ss._edge_identity(_edge("burn")) != ss._edge_identity(_edge("bum"))
    assert ss._edge_identity(_edge("S5")) != ss._edge_identity(_edge("SS"))
    assert len(ss._current_edges(
        [_edge("e1", "personal"), _edge("e2", "project")],
        ["personal", "project", "personal"])) == 2
