"""queries/eval separator+CN+attestation hardening (Страж probe 2026-12-16).

Separator/slash/colon/backslash twins refused in quality labels,
retrieval case_ids and search group_ids alike; Cn invisibles refused
in EvalCase.query; _revalidated reads stored fields past subclass
descriptors; edge dedupe folds uuid twins; present-but-unreadable
attributes/state fail closed; _edge_list truncation is signalled,
never silent; empty suite claims nothing.
"""
import math
from datetime import datetime, timedelta, timezone
from types import MappingProxyType, SimpleNamespace

import pytest

import queries.search_strategies as ss
from core.graphrag_policy import RetrievalMode
from eval.retrieval_eval import EvalCase, evaluate_case, evaluate_suite
from queries.quality_check import summarize_graph_quality as summarize

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)

# Dash/dot/apostrophe/minus twins + slash/colon/backslash/low-quote twins.
TWIN_GLYPHS = (
    "\u2010",  # hyphen
    "\u00b7",  # middle dot
    "\u2019",  # right single quote
    "\u2212",  # minus
    "\u2215",  # division slash
    "\u2044",  # fraction slash
    "\u29f5",  # reverse solidus operator
    "\u2236",  # ratio (colon twin)
    "\u201a",  # single low-9 quote (comma twin)
)


def _edge(uuid="e1", **overrides):
    edge = SimpleNamespace(
        uuid=uuid,
        group_id="personal",
        invalid_at=None,
        expired_at=None,
        valid_at=NOW - timedelta(hours=1),
        created_at=NOW - timedelta(hours=1),
        attributes={},
    )
    for key, value in overrides.items():
        setattr(edge, key, value)
    return edge


def _case(case_id="case-1", query="What did I decide?"):
    return EvalCase(case_id, query, RetrievalMode.LOCAL, ("episodes",))


# --- 1. _revalidated past subclass descriptors ---------------------------

def test_forged_dict_property_subclass_cannot_attest_invented_case():
    class Forged(EvalCase):
        @property
        def __dict__(self):  # noqa: N807 - the attack itself
            return {
                "case_id": "forged",
                "query": "What did I decide?",
                "expected_mode": RetrievalMode.LOCAL,
                "required_collections": ("episodes",),
                "forbidden_collections": (),
            }

    case = object.__new__(Forged)  # no real stored fields at all
    with pytest.raises(ValueError):
        evaluate_case(case)


def test_raising_dict_property_is_sanitised_to_value_error():
    class Raising(EvalCase):
        @property
        def __dict__(self):  # noqa: N807
            raise RuntimeError("boom /secret/path")

    case = object.__new__(Raising)
    object.__setattr__(case, "case_id", "real-1")
    object.__setattr__(case, "query", "What did I decide?")
    object.__setattr__(case, "expected_mode", RetrievalMode.LOCAL)
    object.__setattr__(case, "required_collections", ("episodes",))
    object.__setattr__(case, "forbidden_collections", ())
    # Stored fields are read past the descriptor: the real case attests,
    # the raw RuntimeError never leaks.
    row = evaluate_case(case)
    assert row["case_id"] == "real-1"


def test_lying_dict_property_does_not_replace_stored_fields():
    class Lying(EvalCase):
        @property
        def __dict__(self):  # noqa: N807
            return {
                "case_id": "forged",
                "query": "What are the main themes?",
                "expected_mode": RetrievalMode.GLOBAL,
                "required_collections": ("communities",),
                "forbidden_collections": (),
            }

    case = object.__new__(Lying)
    object.__setattr__(case, "case_id", "stored-1")
    object.__setattr__(case, "query", "What did I decide?")
    object.__setattr__(case, "expected_mode", RetrievalMode.LOCAL)
    object.__setattr__(case, "required_collections", ("episodes",))
    object.__setattr__(case, "forbidden_collections", ())
    assert evaluate_case(case)["case_id"] == "stored-1"


# --- 2. Cn invisibles in query -------------------------------------------

@pytest.mark.parametrize("glyph", ["\u0378", "\u2065", "\ufff0"])
def test_cn_invisible_in_query_refused(glyph):
    with pytest.raises(ValueError):
        _case(query=f"What did I decide{glyph}?")


def test_query_legal_text_still_accepted():
    assert _case(query="Что решил Велан про café?").case_id == "case-1"


# --- 3+4. Separator twins in label / case_id / group_id ------------------

@pytest.mark.parametrize("glyph", TWIN_GLYPHS)
def test_quality_label_separator_twin_is_malformed(glyph):
    summary = summarize(
        [{"labels": [f"Person{glyph}x"], "cnt": 5}], [{"cnt": 1}])
    assert summary["total_nodes"] == 0
    assert summary["malformed_records"] == 1


@pytest.mark.parametrize("glyph", TWIN_GLYPHS)
def test_case_id_separator_twin_refused(glyph):
    with pytest.raises(ValueError):
        _case(case_id=f"case{glyph}1")


@pytest.mark.parametrize("glyph", TWIN_GLYPHS)
def test_group_id_separator_twin_refused(glyph):
    assert ss._clean_group_id(f"personal{glyph}x") is None


def test_honest_ascii_separators_stay_legal():
    for label in ("Person-x", "Person.x", "Person/x", "Person:x",
                  "Person\\x", "Person'x", "Café", "Велантриец",
                  "Человек Разумный"):
        summary = summarize([{"labels": [label], "cnt": 2}], [{"cnt": 1}])
        assert summary["total_nodes"] == 2, label
        assert summary["malformed_records"] == 0, label
    assert _case(case_id="case-1.x/y:z\\w").case_id == "case-1.x/y:z\\w"
    assert ss._clean_group_id("personal-x.y/z:w\\v") == "personal-x.y/z:w\\v"
    assert ss._clean_group_id("café") == "café"


# --- 5. Edge identity folds uuid twins ------------------------------------

@pytest.mark.parametrize("honest,twin", [
    ("a-b", "a\u2010b"),
    ("a.b", "a\u00b7b"),
    ("abc", "\u0430bc"),          # Cyrillic а
    ("a/b", "a\u2215b"),
    ("ab", "ab\u20dd"),           # combining enclosing circle (Me)
    ("a:b", "a\u2236b"),
    ("a_b", "a\u2017b"),          # double low line
    ("a'b", "a\u2019b"),
    ("a\\b", "a\u29f5b"),
])
def test_edge_dedupe_folds_uuid_twins(honest, twin):
    kept = ss._current_edges([_edge(honest), _edge(twin)], ["personal"])
    assert len(kept) == 1, (honest, twin)


def test_edge_dedupe_keeps_distinct_uuids():
    kept = ss._current_edges(
        [_edge("a-b"), _edge("a_b"), _edge("a/b"), _edge("a\\b"),
         _edge("abc"), _edge("abd"), _edge("café"), _edge("cafe")],
        ["personal"])
    assert len(kept) == 8


# --- 6. Present-but-unreadable attributes fail closed ---------------------

@pytest.mark.parametrize("attributes", [
    [("deleted", True)],
    "deleted",
    1,
    MappingProxyType({"deleted": True}),
])
def test_unreadable_attributes_block_edge(attributes):
    kept = ss._current_edges([_edge(attributes=attributes)], ["personal"])
    assert kept == []


def test_attributes_none_and_absent_are_legitimate():
    # attributes=None is the documented "no stored properties" spelling;
    # a genuinely absent attributes field is likewise not a mark.
    assert len(ss._current_edges(
        [_edge(attributes=None)], ["personal"])) == 1
    edge = _edge()
    del edge.attributes
    assert len(ss._current_edges([edge], ["personal"])) == 1
    assert len(ss._current_edges(
        [_edge(attributes={"deleted": True})], ["personal"])) == 0


# --- 7. _edge_list truncation is signalled, never silent ------------------

def test_edge_list_truncation_signalled():
    snapshot = ss._edge_list(list(range(5000)))
    assert len(snapshot) == 1000
    assert snapshot.truncated is True
    assert snapshot.total == 5000
    exact = ss._edge_list(list(range(1000)))
    assert exact.truncated is False
    assert ss._edge_list("edges") == []


def test_current_edges_refuses_truncated_input():
    edges = [_edge(f"e{i}") for i in range(5000)]
    with pytest.raises(ValueError):
        ss._current_edges(edges, ["personal"])


def test_current_edges_refuses_truncated_group_ids():
    group_ids = [f"g{i}" for i in range(1000)] + ["personal"]
    with pytest.raises(ValueError):
        ss._current_edges([_edge()], group_ids)


# --- 8. Present-null state is malformed -----------------------------------

def test_present_null_state_is_malformed_nodes_and_edges():
    summary = summarize(
        [{"labels": ["Person"], "cnt": 5, "state": None}],
        [{"cnt": 3, "state": None}])
    assert summary["total_nodes"] == 0
    assert summary["total_edges"] == 0
    assert summary["malformed_records"] == 2


def test_absent_state_still_visible_and_explicit_visible_ok():
    summary = summarize(
        [{"labels": ["Person"], "cnt": 5},
         {"labels": ["Person"], "cnt": 2, "state": "visible"}],
        [{"cnt": 3}, {"cnt": 1, "state": "visible"}])
    assert summary["total_nodes"] == 7
    assert summary["total_edges"] == 4
    assert summary["malformed_records"] == 0


def test_driver_record_state_presence_via_keys():
    class Record:
        def __init__(self, data):
            self._data = data

        def keys(self):
            return list(self._data)

        def get(self, key, default=None):
            return self._data.get(key, default)

    summary = summarize(
        [Record({"labels": ["Person"], "cnt": 5}),
         Record({"labels": ["Person"], "cnt": 7, "state": None})],
        [Record({"cnt": 3}), Record({"cnt": 4, "state": None})])
    assert summary["total_nodes"] == 5
    assert summary["total_edges"] == 3
    assert summary["malformed_records"] == 2


# --- 9. Small alignments ---------------------------------------------------

def test_zero_count_edge_row_is_malformed_like_node():
    summary = summarize(
        [{"labels": ["Ghost"], "cnt": 0}, {"labels": ["Person"], "cnt": 2}],
        [{"cnt": 0}, {"cnt": 3}])
    assert summary["total_nodes"] == 2
    assert summary["total_edges"] == 3
    assert summary["malformed_records"] == 2


@pytest.mark.parametrize("hours", [True, "24", None, [24]])
def test_recent_edges_hours_wrong_type_clean_error(hours):
    with pytest.raises(TypeError):
        ss._recent_edges([_edge()], ["personal"], now=NOW, hours=hours)


@pytest.mark.parametrize("hours", [math.nan, math.inf, -math.inf,
                                   10 ** 9, 0, -1])
def test_recent_edges_hours_out_of_range_clean_error(hours):
    with pytest.raises(ValueError):
        ss._recent_edges([_edge()], ["personal"], now=NOW, hours=hours)


def test_recent_edges_hours_legal_values():
    assert len(ss._recent_edges(
        [_edge()], ["personal"], now=NOW, hours=24)) == 1
    assert len(ss._recent_edges(
        [_edge()], ["personal"], now=NOW, hours=0.5)) == 0


def test_empty_suite_claims_nothing():
    result = evaluate_suite([])
    assert result["case_count"] == 0
    assert result["claims"]["measures_policy_routing"] is False
    assert result["claims"]["measures_context_shape"] is False


def test_nonempty_suite_claims_routing_and_shape():
    result = evaluate_suite([_case()])
    assert result["claims"]["measures_policy_routing"] is True
    assert result["claims"]["measures_context_shape"] is True
