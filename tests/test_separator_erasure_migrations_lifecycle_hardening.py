"""Strazh probe 2026-12-16 16:37, Kuznets-2 slice: separator/dot twins,
erasure target_label + dry-run area groups, migration checksum binding,
driver-boundary sanitisation/timeouts, lifecycle candidate size cap."""
import asyncio
from types import SimpleNamespace

import pytest

from core import erasure_dry_run as dr
from core import erasure_scope as es
from core import identity, memory_lifecycle as ml, migrations as mig
from core.migrations import Migration

SEP = "velan\u2010x"   # hyphen look-alike of velan-x
DOT = "ep\u00b71"      # middle-dot look-alike of ep.1
SECRET = "bolt://neo4j:SECRET_PW@host:7687"


# --- 1 separator/dot twins -------------------------------------------------
def test_separator_dot_twins_refused_honest_ids_kept():
    assert mig._is_canonical_migration_id("001\u2010x.cypher") is False
    assert mig._is_canonical_migration_id("001\u00b7cypher") is False
    assert mig._is_canonical_migration_id("001_init.cypher") is True
    assert ml._clean_candidate_uuid("acc\u20101") is None
    assert ml._clean_candidate_uuid(DOT) is None
    assert ml._clean_candidate_uuid("acc-1") == "acc-1"
    assert ml._clean_candidate_uuid("ep.1") == "ep.1"
    assert es._inert_id(SEP) is None
    assert es._inert_id(DOT) is None
    assert es._inert_id("velan-x") == "velan-x"
    assert dr._inert_id(SEP) is None
    assert dr._inert_id(DOT) is None
    assert dr._inert_id("group-a") == "group-a"


def test_lifecycle_separator_twin_is_not_second_candidate():
    cand = lambda u: {"uuid": u, "origin_class": "owner", "recall_count": 9,
                      "unique_queries": 9,
                      "signals": {k: 1.0 for k in ml.PROMOTION_WEIGHTS}}
    plan = ml.plan_consolidation([cand("acc-1"), cand("acc\u20101")])
    decisions = [c["explanation"]["decision"] for c in plan["candidates"]]
    assert decisions == ["PROMOTE_CANDIDATE", "KEEP_EPISODIC"]


# --- 2 scope_erasure target_label closed set -------------------------------
class _Res:
    def __init__(self, records):
        self.records = records


class _ScopeDriver:
    def __init__(self, tomb):
        self.tomb, self.queries = tomb, []

    async def execute_query(self, cypher, **kw):
        self.queries.append(cypher)
        if "properties(t)" in cypher:
            return _Res([{"t": self.tomb}])
        if "scope_lease=$tok" in cypher and "count(t)" in cypher:
            return _Res([{"c": 1}])
        if "scope_affected_ids" in cypher:
            return _Res([{"event": kw["e"]}])
        if "status='SCOPED'" in cypher:
            return _Res([{"event": kw["e"]}])
        return _Res([])


def _scope(label):
    tomb = {"status": "PENDING_SCOPE", "target_uuid": "ep1",
            "group_id": "personal", "valid_at": None,
            "seed_entities": ["ent1"], "seed_edges": [],
            "target_label": label}
    g = SimpleNamespace(driver=_ScopeDriver(tomb))
    return g, asyncio.run(es.scope_erasure(g, "ev1"))


@pytest.mark.parametrize("label", [None, "episodic", "Episodic\u200b", 123,
                                   "User", "", "Episodic "])
def test_scope_erasure_garbage_target_label_fails_closed(label):
    tomb = {"status": "PENDING_SCOPE", "target_uuid": "ep1",
            "group_id": "personal", "valid_at": None,
            "seed_entities": [], "seed_edges": [], "target_label": label}
    g = SimpleNamespace(driver=_ScopeDriver(tomb))
    with pytest.raises(ValueError):
        asyncio.run(es.scope_erasure(g, "ev1"))
    # No lease claim / publish was attempted for the garbage label.
    assert not any("SCOPED" in q or "scope_lease=$tok" in q
                   for q in g.driver.queries)


def test_scope_erasure_honest_entity_label_still_scopes():
    _, out = _scope("Entity")
    assert out["status"] == "SCOPED"


# --- 3 dry_run area.groups --------------------------------------------------
def test_dry_run_area_groups_touched_and_paused(monkeypatch):
    async def fake_rows(graphiti, cypher, **kw):
        if "n.deleted = true" in cypher and "head(labels" in cypher:
            return [{"label": "Episodic", "grp": "group-a", "n": 1}]
        if "e.deleted = true" in cypher:
            return [{"uuid": "ep1", "grp": "group-a"}]
        if "DISTINCT e.group_id" in cypher:
            return [{"g": "group-a"}, {"g": "group-c"}]
        if "AS c" in cypher:
            return [{"c": 0}]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return es.Seed("ep1", "group-a", "", [], [])

    async def fake_area(graphiti, seed):
        area = es.Area()
        area.entities = {"ent1": "mixed"}
        area.groups = {"ent1": "group-c"}
        return area

    monkeypatch.setattr(dr, "_rows", fake_rows)
    monkeypatch.setattr(dr, "seed_from_node", fake_seed)
    monkeypatch.setattr(dr, "compute_area", fake_area)
    rep = asyncio.run(dr.dry_run(object()))
    assert "group-c" in rep["groups_touched_after_migration"]
    assert "group-c" not in rep["groups_untouched_after_migration"]
    assert "group-c" in rep["reasons"]["GROUP_WRITE_PAUSE"]
    assert rep["scope_complete"] is True


def test_dry_run_malformed_area_group_is_incomplete(monkeypatch):
    async def fake_rows(graphiti, cypher, **kw):
        if "n.deleted = true" in cypher and "head(labels" in cypher:
            return [{"label": "Episodic", "grp": "group-a", "n": 1}]
        if "e.deleted = true" in cypher:
            return [{"uuid": "ep1", "grp": "group-a"}]
        if "DISTINCT e.group_id" in cypher:
            return [{"g": "group-a"}]
        if "AS c" in cypher:
            return [{"c": 0}]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return es.Seed("ep1", "group-a", "", [], [])

    async def fake_area(graphiti, seed):
        area = es.Area()
        area.entities = {"ent1": "mixed"}
        area.groups = {"ent1": SEP}  # look-alike group: unknown, not clean
        return area

    monkeypatch.setattr(dr, "_rows", fake_rows)
    monkeypatch.setattr(dr, "seed_from_node", fake_seed)
    monkeypatch.setattr(dr, "compute_area", fake_area)
    rep = asyncio.run(dr.dry_run(object()))
    assert rep["scope_complete"] is False
    assert SEP not in rep["groups_touched_after_migration"]


# --- 4 migrations checksum binding + error echo caps ------------------------
def test_migration_empty_statements_rejected():
    with pytest.raises(ValueError):
        Migration(migration_id="002.cypher", checksum="y", statements=[])


def test_migration_error_echo_capped_and_sanitised():
    with pytest.raises(ValueError) as exc:
        Migration(migration_id="z" * 100000, checksum="x",
                  statements=["RETURN 1"])
    assert len(str(exc.value)) < 300

    class D:
        async def execute_query(self, *a, **kw):
            return _Res([{"id": "q" * 50000 + "\nSECRET", "checksum": "x",
                          "status": "applied", "applied_at": None}])

    with pytest.raises(RuntimeError) as exc2:
        asyncio.run(mig.applied_migrations(SimpleNamespace(driver=D())))
    assert len(str(exc2.value)) < 300
    assert "SECRET" not in str(exc2.value)
    assert "\n" not in str(exc2.value)


class _LedgerDriver:
    """In-memory ledger honouring the claim/flip contract."""

    def __init__(self):
        self.rows, self.executed = {}, []

    async def execute_query(self, query, **kw):
        self.executed.append(query)
        if "RETURN m.migration_id AS id, m.checksum AS checksum" in query:
            return _Res([{"id": k, **v} for k, v in self.rows.items()])
        if "MERGE (m:Migration" in query:
            row = self.rows.setdefault(kw["id"], {
                "checksum": kw["checksum"], "status": "applying",
                "claim_token": kw["token"], "applied_at": None,
                "content_checksum": kw.get("content_checksum")})
            return _Res([{"status": row["status"],
                          "claim_token": row["claim_token"],
                          "checksum": row["checksum"],
                          "content_checksum": row.get("content_checksum")}])
        if "SET m.status = 'applied'" in query:
            self.rows[kw["id"]].update(status="applied", claim_token=None)
            return _Res([{"id": kw["id"]}])
        return _Res([])


def test_migration_checksum_bound_to_statements_at_apply():
    d = _LedgerDriver()
    g = SimpleNamespace(driver=d)
    out = asyncio.run(mig.apply_migrations(g, migrations=[
        Migration("001.cypher", "x", ["CREATE (n)"])]))
    assert out["applied"] == 1
    # Same opaque checksum, different statements: the recorded content
    # digest must refuse the skip instead of attesting the new content.
    with pytest.raises(RuntimeError, match="checksum"):
        asyncio.run(mig.apply_migrations(g, migrations=[
            Migration("001.cypher", "x", ["MATCH (n) DELETE n"])]))
    assert "MATCH (n) DELETE n" not in d.executed
    # Identical content still skips honestly.
    out = asyncio.run(mig.apply_migrations(g, migrations=[
        Migration("001.cypher", "x", ["CREATE (n)"])]))
    assert out["skipped"] == 1


# --- 5 driver boundary: sanitised errors + timeout bound --------------------
class _BoomDriver:
    async def execute_query(self, *a, **kw):
        raise RuntimeError(SECRET)


class _HangDriver:
    async def execute_query(self, *a, **kw):
        await asyncio.sleep(3600)


def test_driver_errors_do_not_leak_secret():
    boom = SimpleNamespace(driver=_BoomDriver())
    for coro in (mig._execute(_BoomDriver(), "RETURN 1"),
                 es._rows(boom, "RETURN 1"),
                 es._mark(boom, "ev1", "Entity", {"e1": "mixed"}),
                 es._purge(boom, 1, "Entity", ["e1"]),
                 es._commit(boom, 1, "ev1:", "Entity",
                            [{"uuid": "e1", "summary": "s",
                              "evidence": "ev"}])):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(coro)
        assert "SECRET_PW" not in str(exc.value)


def test_identity_ensure_ready_error_sanitised(monkeypatch):
    class BoomClient:
        async def ensure_ready(self):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(identity, "get_graphiti_client", lambda: BoomClient())
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(identity.ensure_user_identity_entity(
            "velan", "Velan", group_id="personal"))
    assert "SECRET_PW" not in str(exc.value)


def test_driver_hang_is_bounded(monkeypatch):
    monkeypatch.setattr(mig, "_DRIVER_TIMEOUT", 0.05)
    monkeypatch.setattr(es, "_DRIVER_TIMEOUT", 0.05, raising=False)
    monkeypatch.setattr(identity, "_QUERY_TIMEOUT_SECONDS", 0.05)
    hang = SimpleNamespace(driver=_HangDriver())

    class HangClient:
        async def ensure_ready(self):
            await asyncio.sleep(3600)

    monkeypatch.setattr(identity, "get_graphiti_client", lambda: HangClient())
    for coro in (mig._execute(_HangDriver(), "RETURN 1"),
                 es._rows(hang, "RETURN 1"),
                 es._mark(hang, "ev1", "Entity", {"e1": "mixed"}),
                 es._purge(hang, 1, "Entity", ["e1"]),
                 es._commit(hang, 1, "ev1:", "Entity",
                            [{"uuid": "e1", "summary": "s",
                              "evidence": "ev"}]),
                 identity.ensure_user_identity_entity(
                     "velan", "Velan", group_id="personal")):
        import time
        t0 = time.perf_counter()
        with pytest.raises((RuntimeError, TimeoutError)):
            asyncio.run(asyncio.wait_for(coro, timeout=5))
        # The module's own bound (0.05s), not the test's outer 5s guard.
        assert time.perf_counter() - t0 < 2


# --- 6 lifecycle candidate dict cap -----------------------------------------
def test_lifecycle_huge_candidate_dict_fails_closed():
    huge = {f"k{i}": i for i in range(200000)}
    huge.update({"uuid": "acc1", "origin_class": "owner", "recall_count": 9,
                 "unique_queries": 9,
                 "signals": {k: 1.0 for k in ml.PROMOTION_WEIGHTS}})
    plan = ml.plan_consolidation([huge])
    assert plan["candidates"][0]["explanation"]["decision"] == "KEEP_EPISODIC"
