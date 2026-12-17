"""Quarantine markers are exact "<event_id>:<cls>", never a prefix match.

":" is a legal id character (guard _clean_id and scope _inert_id both
accept "ev:derived"; minted event ids are uuid4 but legacy/foreign
tombstones are read back from the graph). Matching/stripping markers by
the "event_id:" prefix made event "ev" own the markers of event
"ev:derived" ("ev:derived:exposed"): marking, committing or closing
"ev" stripped another open erasure's quarantine, reopening its objects,
and rebuild("ev") could purge objects marked only by the other event
(probe 2026-12-16, HOLES=4). The class set is closed, so every site now
matches the exact finite marker list.
"""
import asyncio
import inspect

import pytest

from core import erasure_scope as es
from core.erasure_guard import _clean_id

OTHER = "ev:derived:exposed"   # event "ev:derived", cls exposed
OWN = "ev:mixed"
UNRELATED = "ev2:pure"
MARKERS = [OTHER, OWN, UNRELATED]


class Res:
    def __init__(self, records):
        self.records = records


class Driver:
    def __init__(self, records=None):
        self.calls = []
        self.records = records or []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return Res(self.records)


class G:
    def __init__(self, records=None):
        self.driver = Driver(records)


def run(coro):
    return asyncio.run(coro)


def kept_after_strip(cypher, params, markers=MARKERS):
    assert "NOT m IN $markers" in cypher
    assert "STARTS WITH" not in cypher
    return [m for m in markers if m not in params["markers"]]


def test_colon_event_id_is_a_legal_identity_on_both_mirrors():
    assert _clean_id("ev:derived", "event_id") == "ev:derived"
    assert es._inert_id("ev:derived") == "ev:derived"


def test_event_markers_are_the_exact_closed_class_list():
    assert es._event_markers("ev") == [
        "ev:derived", "ev:exposed", "ev:mixed", "ev:pure"]
    assert es._event_markers("ev:derived") == [
        "ev:derived:derived", "ev:derived:exposed",
        "ev:derived:mixed", "ev:derived:pure"]
    # No marker of one event is a marker of the other, either direction.
    assert not set(es._event_markers("ev")) & set(es._event_markers("ev:derived"))


@pytest.mark.parametrize("label", ["Entity", "edge", "Community", "Episodic"])
def test_mark_strips_only_own_markers(label):
    g = G()
    run(es._mark(g, "ev", label, {"e1": "exposed"}))
    cypher, params = g.driver.calls[0]
    kept = kept_after_strip(cypher, params)
    assert OTHER in kept and UNRELATED in kept and OWN not in kept
    assert params["prefix"] == "ev:"          # append side unchanged


def test_mark_colon_event_strips_its_own_marker_not_the_short_events():
    g = G()
    run(es._mark(g, "ev:derived", "Entity", {"e1": "pure"}))
    cypher, params = g.driver.calls[0]
    kept = kept_after_strip(cypher, params)
    assert OTHER not in kept                  # its own old marker replaced
    assert OWN in kept and UNRELATED in kept


@pytest.mark.parametrize("label,item", [
    ("edge", {"uuid": "e1", "fact": "f", "evidence": "ev:re_extracted"}),
    ("Entity", {"uuid": "e1", "summary": "s", "evidence": "ev:rebuilt"}),
])
def test_commit_reopen_strips_only_own_markers(label, item):
    g = G(records=[{"n": 1}])
    run(es._commit(g, 3, "ev:", label, [item]))
    cypher, params = g.driver.calls[0]
    kept = kept_after_strip(cypher, params)
    assert OTHER in kept and UNRELATED in kept and OWN not in kept


def test_close_event_counts_only_own_markers():
    g = G(records=[{"status": "SCOPED"}])
    run(es._close_event(g, "ev", "ev:", 0))
    cypher, params = g.driver.calls[0]
    assert "m IN $marks" in cypher and "STARTS WITH" not in cypher
    assert OTHER not in params["marks"] and UNRELATED not in params["marks"]
    assert "ev:exposed" in params["marks"]


def test_mark_late_write_strips_exact_marker_list_cypher_side():
    g = G(records=[{"marked": 1, "events": ["ev"]}])
    run(es.mark_late_write(g, "grp", 1, ["ep1"]))
    cypher, _ = g.driver.calls[0]
    assert "STARTS WITH t.event_id" not in cypher
    for cls in ("pure", "mixed", "exposed", "derived"):
        assert f"t.event_id + ':{cls}'" in cypher
    assert cypher.count("NOT m IN [t.event_id") == 3   # entity, edge, community


def test_no_prefix_marker_predicate_remains_in_module():
    source = inspect.getsource(es)
    assert "STARTS WITH $prefix" not in source
    assert "STARTS WITH $p" not in source
    assert "STARTS WITH t.event_id" not in source
