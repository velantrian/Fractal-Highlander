"""Erasure scope boundary: bounded rows, exact identities, honest aggregates.

A scope that silently truncates, seeds from a bare string, widens on
any_group="false" or attests a dirty count publishes an area that never
touched the real objects. Every dirty input here must fail closed or hold
the object, never purge/reopen it.
"""
import asyncio

import pytest

from core import erasure_scope as es
from core.erasure_guard import ErasureFenceChanged


class Res:
    def __init__(self, records):
        self.records = records


class Driver:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return Res(self.handler(cypher, params))


class G:
    def __init__(self, handler):
        self.driver = Driver(handler)


def run(coro):
    return asyncio.run(coro)


# --- _rows bound -----------------------------------------------------------

def test_rows_cap_refuses_partial_area_and_stops_consuming():
    consumed = 0

    def gen():
        nonlocal consumed
        for i in range(es.MAX_ROWS + 5000):
            consumed += 1
            yield {"x": i}

    g = G(lambda c, p: gen())
    with pytest.raises(es.ErasureScopeTooLarge):
        run(es._rows(g, "MATCH ..."))
    assert consumed == es.MAX_ROWS + 1


def test_rows_under_cap_unchanged():
    g = G(lambda c, p: [{"x": 1}, {"x": 2}])
    assert run(es._rows(g, "MATCH ...")) == [{"x": 1}, {"x": 2}]


# --- seed / tombstone identity ---------------------------------------------

def test_seed_bare_string_is_not_a_list_of_ids():
    with pytest.raises(ValueError):
        es._seed({"target_uuid": "u1", "group_id": "g", "seed_entities": "abc", "seed_edges": []})
    with pytest.raises(ValueError):
        es._seed({"target_uuid": "u1", "group_id": " g ", "seed_entities": [], "seed_edges": []})
    seed = es._seed({"target_uuid": "u1", "group_id": None, "valid_at": None,
                     "seed_entities": ["e1", "e1", "e2"], "seed_edges": None})
    assert seed.entities == ["e1", "e2"] and seed.group_id == "" and seed.edges == []


def test_load_duplicate_or_malformed_tombstone_refused():
    dup = G(lambda c, p: [{"t": {"status": "A"}}, {"t": {"status": "B"}}])
    with pytest.raises(ValueError):
        run(es._load(dup, "ev1"))
    bad = G(lambda c, p: [{"t": "oops"}])
    with pytest.raises(ValueError):
        run(es._load(bad, "ev1"))
    empty = G(lambda c, p: [])
    with pytest.raises(LookupError):
        run(es._load(empty, "ev1"))
    with pytest.raises(ValueError):
        run(es._load(empty, "ev\nforged"))


def test_seed_from_node_exact_bool_and_duplicate_identity():
    g = G(lambda c, p: [{"g": "grp", "va": None, "ents": ["e1"], "edges": []}])
    with pytest.raises(TypeError):
        run(es.seed_from_node(g, "u1", flagged_only="false"))
    dup = G(lambda c, p: [{"g": "grp", "va": None, "ents": [], "edges": []}] * 2)
    with pytest.raises(ValueError):
        run(es.seed_from_node(dup, "u1"))
    dirty = G(lambda c, p: [{"g": "grp", "va": None, "ents": [None, "e1"], "edges": []}])
    with pytest.raises(ValueError):
        run(es.seed_from_node(dirty, "u1"))


def test_scope_claim_dirty_count_does_not_claim_lease():
    def handler(c, p):
        if "properties(t)" in c:
            return [{"t": {"status": "PENDING_SCOPE", "target_uuid": "u1", "group_id": "g",
                           "valid_at": "", "target_label": "Entity"}}]
        if "RETURN count(t) AS c" in c:
            return [{"c": True}]            # True == 1 must not claim
        raise AssertionError(f"unexpected write after dirty claim: {c[:60]}")

    out = run(es.scope_erasure(G(handler), "ev1"))
    assert out["scoping"] == "in_progress_elsewhere"


# --- quarantine marking -----------------------------------------------------

def test_mark_refuses_forged_class_and_lookalike_uuid():
    g = G(lambda c, p: [])
    with pytest.raises(ValueError):
        run(es._mark(g, "ev1", "Entity", {"e1": "pure\nev2:derived"}))
    with pytest.raises(ValueError):
        run(es._mark(g, "ev1", "Entity", {" e1 ": "pure"}))
    assert g.driver.calls == []


# --- close / purge / commit aggregates --------------------------------------

def test_close_event_prefix_and_result_honesty():
    g = G(lambda c, p: [])
    with pytest.raises(ValueError):
        run(es._close_event(g, "ev1", "ev2:"))          # another event's marks
    assert g.driver.calls == []
    with pytest.raises(ValueError):
        run(es._close_event(g, "ev1", "ev1:"))          # empty aggregate, not IndexError
    dirty = G(lambda c, p: [{"status": "RESOLVED\nforged"}])
    with pytest.raises(ValueError):
        run(es._close_event(dirty, "ev1", "ev1:"))


def test_purge_commit_fenced_count_exact():
    empty = G(lambda c, p: [])
    with pytest.raises(ErasureFenceChanged):
        run(es._purge(empty, 1, "edge", ["a1"]))
    bool_n = G(lambda c, p: [{"n": True}])
    with pytest.raises(ErasureFenceChanged):
        run(es._purge(bool_n, 1, "edge", ["a1"]))
    ok = G(lambda c, p: [{"n": 1}])
    run(es._purge(ok, 1, "edge", ["a1", "a1"]))         # duplicates deduped before count check
    with pytest.raises(ValueError):
        run(es._commit(ok, 1, "ev1:", "edge",
                       [{"uuid": "a1", "fact": "f", "evidence": "e"},
                        {"uuid": "a1", "fact": "f", "evidence": "e"}]))


# --- late-write containment --------------------------------------------------

def test_mark_late_write_no_truthiness_widening():
    g = G(lambda c, p: [{"marked": 0, "events": []}])
    with pytest.raises(TypeError):
        run(es.mark_late_write(g, None, 0, ["u1"], any_group="false"))
    with pytest.raises(ValueError):
        run(es.mark_late_write(g, "g", 0, "u1"))        # bare string is not a list
    with pytest.raises(ValueError):
        run(es.mark_late_write(g, "g", True, ["u1"]))   # bool revision
    with pytest.raises(ValueError):
        run(es.mark_late_write(g, " g ", 0, ["u1"]))    # look-alike group
    assert g.driver.calls == []
    out = run(es.mark_late_write(g, "g", 3, ["u1", "u1"]))
    assert out == {"marked": 0, "events": []}
    assert g.driver.calls[0][1]["u"] == ["u1"]


# --- rebuild: batching + dirty objects held, never purged --------------------

def _rebuild_graph(edges, ents, live, mentions=None, incident=None, holds=0):
    mentions = mentions or {}
    incident = incident or []

    def handler(c, p):
        if "RETURN count(id) AS n" in c or "RETURN count(it) AS n" in c:
            return [{"n": len(p.get("ids") or p.get("items"))}]
        if "RETURN t.status AS status" in c:
            return [{"status": "SCOPED"}]
        if "FractalErasureControl" in c:
            return [{"revision": 7, "open": True}]
        if "t.status IN" in c and "FractalErasure" in c:
            return [{"e": "ev1", "g": "grp", "h": [], "s": "SCOPED"}]
        if "FractalIngestClaim" in c and "count(c) AS n" in c:
            return [{"n": holds}]
        if "RELATES_TO]->(t:Entity)" in c:
            return edges
        if "MATCH (n:Entity)" in c:
            return ents
        if "count(n) AS n" in c:
            return [{"n": 0}]
        if "e.uuid IN $u" in c:
            return [{"u": u} for u in live]
        if "UNWIND $ids AS id" in c:
            return [{"uuid": i, "c": mentions.get(i, 0)} for i in p["ids"]]
        if "a.uuid IN $ids" in c:
            return incident
        if "RETURN t.status AS status" in c:
            return [{"status": "SCOPED"}]
        if "RETURN count(id) AS n" in c or "RETURN count(it) AS n" in c:
            return [{"n": len(p.get("ids") or p.get("items"))}]
        if "MATCH (e:Episodic {group_id:$g})" in c:
            return [{"c": "live text"}]
        raise AssertionError(f"unhandled query: {c[:80]}")

    return G(handler)


def test_rebuild_batches_live_sources_and_holds_dirty_edges():
    edges = [
        {"uuid": "edge1", "g": "grp", "fact": "A is B.", "name": "IS",
         "episodes": ["ep1"], "s": "ent1", "t": "ent2"},
        {"uuid": "edge1", "g": "grp", "fact": "A is B.", "name": "IS",
         "episodes": ["ep1"], "s": "ent1", "t": "ent2"},          # duplicate row
        {"uuid": "edge2", "g": "grp", "fact": "C is D.", "name": "IS",
         "episodes": "ep1", "s": "ent1", "t": "ent2"},            # unreadable sources: held, not purged
        {"uuid": "edge3", "g": "grp", "fact": "E is F.", "name": "IS",
         "episodes": ["gone"], "s": "ent1", "t": "ent2"},         # no live source: purged
    ]

    async def extractor(ep):
        return [{"source": "ent1", "target": "ent2", "fact": "A is B.",
                 "name": "IS", "input_sha256": "abc"},
                "junk", {"source": 1, "target": "ent2", "fact": "x"}]

    g = _rebuild_graph(edges, [], live=["ep1"])
    out = run(es.rebuild_area(g, "ev1", extractor=extractor))
    assert out["re_extracted_edges"] == 1
    assert out["purged_unsupported_edges"] == 1
    assert out["held_unmatched_edges"] == 2                       # duplicate + dirty, counted once each
    live_queries = [c for c, _ in g.driver.calls if "e.uuid IN $u" in c]
    assert len(live_queries) == 1                                 # batched, not one per edge


def test_rebuild_dirty_extractor_output_holds_not_crashes():
    edges = [{"uuid": "edge1", "g": "grp", "fact": "A is B.", "name": "IS",
              "episodes": ["ep1"], "s": "ent1", "t": "ent2"}]

    async def extractor(ep):
        return "not-a-list"

    out = run(es.rebuild_area(_rebuild_graph(edges, [], live=["ep1"]), "ev1", extractor=extractor))
    assert out["held_unmatched_edges"] == 1 and out["re_extracted_edges"] == 0


def test_rebuild_entity_batch_and_dirty_incident_held():
    ents = [{"uuid": "ent1", "g": "grp", "name": "Ent One"},
            {"uuid": "ent2", "g": "grp", "name": "Ent Two"}]
    incident = [{"owner": "ent1", "uuid": "edge9", "fact": "A is B.", "marks": "many", "ts": "2026"}]
    g = _rebuild_graph([], ents, live=[], mentions={"ent1": 2, "ent2": 0}, incident=incident)
    out = run(es.rebuild_area(g, "ev1"))
    assert out["held_entities"] == 1                              # unreadable mark count: held
    assert out["purged_unsupported_entities"] == 1                # ent2: no live mention
    mention_queries = [c for c, _ in g.driver.calls if "UNWIND $ids AS id" in c and "MENTIONS" in c]
    assert len(mention_queries) == 1


def test_rebuild_empty_hold_aggregate_is_unknown_not_zero():
    def handler(c, p):
        if "FractalErasureControl" in c:
            return [{"revision": 7, "open": True}]
        if "t.status IN" in c:
            return [{"e": "ev1", "g": "grp", "h": [], "s": "SCOPED"}]
        return []                                                  # holds aggregate missing

    with pytest.raises(ValueError):
        run(es.rebuild_area(G(handler), "ev1"))
