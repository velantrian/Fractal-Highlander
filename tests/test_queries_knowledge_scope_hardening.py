"""Queries/knowledge scope hardening: deleted/quarantined/scope honesty.

Soft-deleted or quarantined edges printed as current facts, a 2020
fact counted as "recent", a dirty canonical group id silently
narrowing scope, missing currency fields read as current, dead nodes
eating the context limit, foreign duplicates killing canonical nodes,
unscoped dedupe mutations, merges attesting success without reading
the driver result, silent summary/tag loss, a second namespace hidden
behind a global seen-set, malformed rows vanishing from scan counts,
quality totals counting tombstones as live, one uuid speaking from
two groups depending on row order, and protected labels padded past
the fold cap. Invented data only; Cypher is checked as text through
fake drivers, never against a live database.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import queries.dedupe as dd
import queries.dedupe_entities as de
import queries.quality_check as qc
import queries.search_strategies as ss
from knowledge.retrieval import _fold, search_knowledge
from queries.context_builder import build_agent_context
from queries.quality_check import summarize_graph_quality

NOW = datetime.now(timezone.utc)


def _ss_edge(**kw):
    base = dict(source_node_uuid="a", target_node_uuid="b",
                relationship_type="REL", group_id="g1", uuid="u1",
                invalid_at=None, expired_at=None, valid_at=None,
                deleted=False, erasure_quarantined=False,
                erasure_quarantine=None)
    base.update(kw)
    return NS(**base)


# 1. search_strategies: deleted/quarantined edges are not current facts.

def test_search_current_edges_drop_deleted_and_quarantined():
    kept = ss._current_edges([
        _ss_edge(uuid="clean"),
        _ss_edge(uuid="del", deleted=True),
        _ss_edge(uuid="del-corrupt", deleted=1),
        _ss_edge(uuid="quar", erasure_quarantined=True),
        _ss_edge(uuid="quar-list", erasure_quarantine=["evt-1"]),
        _ss_edge(uuid="attr-del", deleted=None,
                 attributes={"deleted": True}),
    ], ["g1"])
    assert [e.uuid for e in kept] == ["clean"]


def test_search_current_edges_raising_deleted_flag_fails_closed():
    class Evil:
        group_id = "g1"
        uuid = "evil"
        invalid_at = None
        expired_at = None
        valid_at = None
        erasure_quarantined = False
        erasure_quarantine = None

        @property
        def deleted(self):
            raise RuntimeError("hidden")

    assert ss._current_edges([Evil(), _ss_edge()], ["g1"])[0].uuid == "u1"
    assert len(ss._current_edges([Evil(), _ss_edge()], ["g1"])) == 1


# 2. Recent Context really filters to the last 24h.

def test_recent_edges_require_provable_timestamp_inside_24h():
    edges = [
        _ss_edge(uuid="old", valid_at=datetime(2020, 1, 1, tzinfo=timezone.utc)),
        _ss_edge(uuid="recent", valid_at=NOW - timedelta(hours=2)),
        _ss_edge(uuid="edge-24h", valid_at=NOW - timedelta(hours=23)),
        _ss_edge(uuid="just-out", valid_at=NOW - timedelta(hours=25)),
        _ss_edge(uuid="future", valid_at=NOW + timedelta(hours=1)),
        _ss_edge(uuid="no-stamp", valid_at=None),
        _ss_edge(uuid="created", valid_at=None,
                 created_at=NOW - timedelta(hours=1)),
        _ss_edge(uuid="garbage", valid_at="not-a-date"),
    ]
    kept = ss._recent_edges(edges, ["g1"], now=NOW)
    assert [e.uuid for e in kept] == ["recent", "edge-24h", "created"]


@pytest.mark.asyncio
async def test_recent_strategy_prints_zero_for_2020_fact(monkeypatch, capsys):
    old = _ss_edge(group_id="personal",
                   valid_at=datetime(2020, 1, 1, tzinfo=timezone.utc))

    class FakeGraphiti:
        async def search(self, query, **kw):
            return [old]

        async def search_(self, query, **kw):
            return NS(edges=[old])

    class FakeClient:
        async def ensure_ready(self):
            return FakeGraphiti()

    monkeypatch.setattr(ss, "get_graphiti_client", lambda: FakeClient())
    await ss.test_search_strategies()
    assert "Recent relationships: 0" in capsys.readouterr().out


# 3. One dirty canonical group id fails the whole scope closed.

def test_canonical_group_ids_fail_closed_on_one_dirty_or_duplicate(monkeypatch):
    def config(**kw):
        memory = NS(personal_group_id="personal", project_group_id="project",
                    knowledge_group_id="knowledge",
                    experience_group_id="experience")
        for key, value in kw.items():
            setattr(memory, key, value)
        return NS(memory=memory)

    monkeypatch.setattr(ss, "get_config", lambda: config())
    assert ss._canonical_group_ids() == [
        "personal", "project", "knowledge", "experience"]
    monkeypatch.setattr(ss, "get_config",
                        lambda: config(project_group_id="bad id"))
    with pytest.raises(ValueError):
        ss._canonical_group_ids()
    monkeypatch.setattr(ss, "get_config",
                        lambda: config(project_group_id="personal"))
    with pytest.raises(ValueError):
        ss._canonical_group_ids()


# 4-6. context_builder fixtures.

def _ctx_edge(src="a", tgt="b", rel="KNOWS", **kw):
    base = dict(group_id="personal", deleted=False,
                erasure_quarantined=False, erasure_quarantine=None,
                invalid_at=None, expired_at=None, valid_at=None)
    base.update(kw)
    return NS(source_node_uuid=src, target_node_uuid=tgt,
              relationship_type=rel, **base)


def _ctx_rec(uuid, name="Node", **kw):
    row = {"uuid": uuid, "labels": ["Entity"], "name": name,
           "summary": None, "content": None, "episode_body": None,
           "deleted": False, "erasure_quarantined": False,
           "erasure_quarantine": None, "group_id": "personal"}
    row.update(kw)
    return row


def _ctx_graphiti(edges, records):
    async def execute_query(query, **kwargs):
        return NS(records=records)

    return NS(search_=AsyncMock(return_value=NS(edges=edges)),
              driver=NS(execute_query=execute_query))


@pytest.mark.asyncio
async def test_context_edge_missing_currency_or_deletion_fields_not_current():
    records = [_ctx_rec("a", "Alice"), _ctx_rec("b", "Bob")]
    for field in ("invalid_at", "expired_at", "valid_at", "deleted",
                  "erasure_quarantined", "erasure_quarantine"):
        edge = _ctx_edge()
        delattr(edge, field)
        out = await build_agent_context(
            _ctx_graphiti([edge], records), "Alice")
        assert out is None, field
    # Present-but-None/False is proven current/visible and renders.
    out = await build_agent_context(
        _ctx_graphiti([_ctx_edge()], records), "Alice")
    assert out is not None and "Alice KNOWS Bob" in out


@pytest.mark.asyncio
async def test_context_node_missing_visibility_keys_not_visible():
    for field in ("deleted", "erasure_quarantined", "erasure_quarantine"):
        rec_a = _ctx_rec("a", "Alice")
        del rec_a[field]
        out = await build_agent_context(
            _ctx_graphiti([_ctx_edge()], [rec_a, _ctx_rec("b", "Bob")]),
            "Alice")
        assert out is None, field
    # Key present with None (property absent in the graph) renders.
    out = await build_agent_context(
        _ctx_graphiti([_ctx_edge()],
                      [_ctx_rec("a", "Alice", deleted=None,
                                erasure_quarantined=None),
                       _ctx_rec("b", "Bob")]),
        "Alice")
    assert out is not None and "Alice KNOWS Bob" in out


@pytest.mark.asyncio
async def test_context_backfills_past_dead_nodes_to_limit():
    edges = [_ctx_edge(f"d{i}", f"e{i}") for i in range(5)]
    edges.append(_ctx_edge("a", "b"))
    records = []
    for i in range(5):
        records.append(_ctx_rec(f"d{i}", f"Dead{i}", deleted=True))
        records.append(_ctx_rec(f"e{i}", f"Gone{i}"))
    records += [_ctx_rec("a", "Alice"), _ctx_rec("b", "Bob")]
    out = await build_agent_context(
        _ctx_graphiti(edges, records), "Alice", context_size="minimal")
    assert out is not None and "Alice KNOWS Bob" in out


@pytest.mark.asyncio
async def test_context_foreign_duplicate_never_kills_canonical_node():
    canonical = _ctx_rec("a", "Alice")
    foreign = _ctx_rec("a", "Mallory", group_id="evil")
    bob = _ctx_rec("b", "Bob")
    for records in ([foreign, canonical, bob], [canonical, foreign, bob]):
        out = await build_agent_context(
            _ctx_graphiti([_ctx_edge()], records), "Alice")
        assert out is not None and "Alice KNOWS Bob" in out
        assert "Mallory" not in out
    # Two canonical copies are still an identity conflict.
    out = await build_agent_context(
        _ctx_graphiti([_ctx_edge()],
                      [canonical, _ctx_rec("a", "Alicia"), bob]), "Alice")
    assert out is None


# 7. Dedupe mutations are namespace-scoped or refused.

class _Driver:
    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or (lambda query, params: [])

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return NS(records=self.handler(query, params))


def test_episode_mutations_require_and_use_group_id():
    driver = _Driver(lambda q, p: [{"purged": 0, "updated": 1}])
    with pytest.raises(ValueError):
        asyncio.run(dd.set_fingerprint(driver, "u1", "a" * 64))
    with pytest.raises(ValueError):
        asyncio.run(dd.mark_duplicate(driver, "u1", "u2"))
    with pytest.raises(ValueError):
        asyncio.run(dd.purge_deleted(driver, 30))
    assert driver.calls == []

    asyncio.run(dd.set_fingerprint(driver, "u1", "a" * 64,
                                   group_id="personal"))
    asyncio.run(dd.mark_duplicate(driver, "u1", "u2", group_id="personal"))
    asyncio.run(dd.purge_deleted(driver, 30, group_id="personal"))
    for query, params in driver.calls:
        assert "group_id" in query
        assert params["group_id"] == "personal"


def test_entity_helpers_require_group_id():
    driver = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(de.fetch_entity_relationships(driver, "u1"))
    with pytest.raises(ValueError):
        asyncio.run(de.merge_entity_properties(driver, ["dup"], "master"))
    with pytest.raises(ValueError):
        asyncio.run(de.merge_entity_relationships(driver, "dup", "master"))
    with pytest.raises(ValueError):
        asyncio.run(de.mark_entity_deleted(driver, "dup", "master"))
    assert driver.calls == []


# 8. Merge attests only verified driver results; master is MATCHed.

def test_merge_relationships_missing_master_refused_without_merge():
    def handler(query, params):
        if "from_count" in query:
            return [{"from_count": 1, "to_count": 0}]
        return [{"moved": 0}]

    driver = _Driver(handler)
    with pytest.raises(RuntimeError):
        asyncio.run(de.merge_entity_relationships(
            driver, "dup", "ghost", group_id="personal"))
    # No relationship MERGE was issued, so no empty master was created.
    assert len(driver.calls) == 1
    assert "MERGE (to" not in driver.calls[0][0]


def test_merge_properties_and_mark_deleted_verify_result():
    def missing_master(query, params):
        if "UNWIND" in query:
            return [{"uuid": "dup", "summary": "s", "tags": []}]
        return [{"updated": 1}]

    with pytest.raises(RuntimeError):
        asyncio.run(de.merge_entity_properties(
            _Driver(missing_master), ["dup"], "ghost", group_id="personal"))

    driver = _Driver(lambda q, p: [{"updated": 0}])
    with pytest.raises(RuntimeError):
        asyncio.run(de.mark_entity_deleted(
            driver, "dup", "master", group_id="personal"))
    assert "group_id:$group_id" in driver.calls[0][0]


def _entity(uuid, group="personal"):
    return {"uuid": uuid, "name": "Graphiti",
            "normalized_name": "graphiti", "group_id": group}


def _dedupe_driver(outgoing, incoming, master_outgoing=()):
    def handler(query, params):
        if "UNWIND" in query:
            return [{"uuid": "b-dup", "summary": "s", "tags": ["t"]},
                    {"uuid": "a-master", "summary": "s", "tags": ["t"]}]
        if "from_count" in query:
            return [{"from_count": 1, "to_count": 1}]
        if "AS moved" in query:
            # Driver moves every fetched candidate row, collapsed or not.
            return [{"moved": len(outgoing) if "target.uuid" in query
                     else len(incoming)}]
        if "AS deleted" in query:
            return [{"deleted": 0}]
        if "AS updated" in query:
            return [{"updated": 1}]
        if params.get("uuid") == "a-master":
            return list(master_outgoing) if "target_uuid" in query else []
        if "target_uuid" in query:
            return list(outgoing)
        return list(incoming)

    return _Driver(handler)


def test_parallel_edges_counted_collapsed_not_transferred():
    outgoing = [{"rel_type": "REL", "target_uuid": "other"},
                {"rel_type": "REL", "target_uuid": "other"}]
    stats = asyncio.run(de.deduplicate_entities(
        _dedupe_driver(outgoing, []),
        [_entity("a-master"), _entity("b-dup")], allow_mutation=True))
    assert stats["relationships_transferred"] == 1
    assert stats["relationships_collapsed"] == 1
    assert stats["entities_merged"] == 1


def test_edge_already_on_master_counted_collapsed():
    outgoing = [{"rel_type": "REL", "target_uuid": "other"}]
    stats = asyncio.run(de.deduplicate_entities(
        _dedupe_driver(outgoing, [], master_outgoing=outgoing),
        [_entity("a-master"), _entity("b-dup")], allow_mutation=True))
    assert stats["relationships_transferred"] == 0
    assert stats["relationships_collapsed"] == 1


# 9. Summary/tag losses are counted; padded tags are not rewritten.

def test_merge_properties_reports_losses_and_drops_padded_tag():
    def handler(query, params):
        if "UNWIND" in query:
            return [
                {"uuid": "dup", "summary": "hidden\u200bsummary",
                 "tags": ["ok", " ok ", "bad\u200btag", 42]},
                {"uuid": "master", "summary": "real", "tags": ["master-tag"]},
            ]
        return [{"updated": 1}]

    driver = _Driver(handler)
    report = asyncio.run(de.merge_entity_properties(
        driver, ["dup"], "master", group_id="personal"))
    assert report == {"summaries_dropped": 1, "tags_dropped": 2,
                      "tags_padded_dropped": 1}
    writes = [c for c in driver.calls if "SET" in c[0]]
    assert writes[0][1]["tags"] == ["master-tag", "ok"]
    assert writes[0][1]["summary"] == "real"


# 10. Fetch identity is (group, uuid); malformed rel rows are kept.

def test_fetch_entities_same_uuid_two_namespaces_both_returned():
    rows = [
        {"uuid": "same", "name": "Graphiti", "group_id": "personal"},
        {"uuid": "same", "name": "Graphiti", "group_id": "project"},
        {"uuid": "SAME", "name": "Graphiti", "group_id": "personal"},
    ]
    entities = asyncio.run(de.fetch_entities(_Driver(lambda q, p: rows)))
    assert [(e["uuid"], e["group_id"]) for e in entities] == [
        ("same", "personal"), ("same", "project")]


def test_fetch_relationships_keeps_malformed_rows_as_unmoved():
    def handler(query, params):
        if "target_uuid" in query:
            return [{"rel_type": "REL"},  # missing target_uuid key
                    {"rel_type": "REL", "target_uuid": "other"}]
        return [{}]  # missing both keys

    rels = asyncio.run(de.fetch_entity_relationships(
        _Driver(handler), "dup", group_id="personal"))
    assert rels["outgoing"] == [
        {"rel_type": None, "target_uuid": None},
        {"rel_type": "REL", "target_uuid": "other"},
    ]
    assert rels["incoming"] == [{"rel_type": None, "source_uuid": None}]
    for query, params in _Driver(handler).calls:
        assert "group_id" in query


# 11. Malformed episode rows are counted in the scan report.

def test_fetch_episodes_malformed_counted_and_reported(monkeypatch, capsys):
    class Boom:
        def __getitem__(self, key):
            raise RuntimeError("forged")

    rows = [Boom(), {"uuid": "u1", "text": "hi", "group_id": "personal",
                     "created_at": None, "reference_time": None}]
    driver = _Driver(lambda q, p: rows)
    episodes, malformed = asyncio.run(dd.fetch_episodes_with_stats(driver))
    assert [e["uuid"] for e in episodes] == ["u1"]
    assert malformed == 1

    class FakeClient:
        async def ensure_ready(self):
            return NS(driver=driver)

    monkeypatch.setattr(dd, "get_graphiti_client", lambda: FakeClient())
    asyncio.run(dd.main(dry_run=True))
    out = capsys.readouterr().out
    assert "Episodes scanned: 2 (usable 1, malformed skipped 1)" in out


# 12. Quality totals count visible only, hidden states broken out.

def test_quality_summary_separates_deleted_quarantined_tombstone():
    summary = summarize_graph_quality(
        [{"labels": ["Person"], "cnt": 5, "state": "visible"},
         {"labels": ["Person"], "cnt": 3, "state": "deleted"},
         {"labels": ["Person"], "cnt": 2, "state": "quarantined"},
         {"labels": ["FractalErasure"], "cnt": 1, "state": "tombstone"},
         {"labels": ["Person"], "cnt": 7, "state": "bogus"}],
        [{"cnt": 4, "state": "visible"},
         {"cnt": 1, "state": "deleted"},
         {"cnt": 1, "state": "quarantined"}],
    )
    assert summary["total_nodes"] == 5
    assert summary["node_breakdown"] == {"Person": 5}
    assert summary["deleted_nodes"] == 3
    assert summary["quarantined_nodes"] == 2
    assert summary["tombstone_nodes"] == 1
    assert summary["total_edges"] == 4
    assert summary["deleted_edges"] == 1
    assert summary["quarantined_edges"] == 1
    assert summary["malformed_records"] == 1


@pytest.mark.asyncio
async def test_quality_queries_classify_state(monkeypatch):
    queries = []

    class Driver:
        async def execute_query(self, query):
            queries.append(query)
            if "labels(n)" in query:
                return NS(records=[{"labels": ["Person"], "cnt": 2,
                                    "state": "visible"},
                                   {"labels": ["Person"], "cnt": 1,
                                    "state": "deleted"}])
            return NS(records=[{"cnt": 3, "state": "visible"}])

    class Client:
        async def ensure_ready(self):
            return NS(driver=Driver())

    monkeypatch.setattr(qc, "get_graphiti_client", lambda: Client())
    summary = await qc.check_graph_quality(return_data=True)
    assert summary["total_nodes"] == 2
    assert summary["deleted_nodes"] == 1
    assert "FractalErasure" in queries[0]
    assert "erasure_quarantined" in queries[0]
    assert "erasure_quarantined" in queries[1]


# 13-14. Knowledge retrieval identity conflicts and fold padding.

class _KnowledgeGraphiti:
    def __init__(self, records):
        self.driver = NS(execute_query=AsyncMock(
            return_value=NS(records=records)))


def _knowledge(records, **kw):
    return asyncio.run(search_knowledge(_KnowledgeGraphiti(records),
                                        "hello", **kw))


def test_knowledge_same_uuid_two_groups_neither_copy_speaks():
    personal = {"kind": "Entity", "uuid": "dup", "group_id": "personal",
                "summary": "personal copy", "score": 2}
    knowledge = {"kind": "Entity", "uuid": "dup", "group_id": "knowledge",
                 "summary": "knowledge copy", "score": 1}
    solo = {"kind": "Entity", "uuid": "solo", "group_id": "knowledge",
            "summary": "solo", "score": 1}
    for rows in ([personal, knowledge, solo], [knowledge, personal, solo]):
        assert [i["uuid"] for i in _knowledge(rows)] == ["solo"]


def test_knowledge_excluded_first_copy_still_conflicts():
    # First copy excluded (imports), second would be deliverable:
    # row order must not resurrect the uuid from another namespace.
    rows = [
        {"kind": "Entity", "uuid": "dup", "group_id": "imports",
         "summary": "imported", "score": 2},
        {"kind": "Entity", "uuid": "dup", "group_id": "personal",
         "summary": "personal", "score": 1},
    ]
    assert _knowledge(rows) == []
    assert _knowledge(list(reversed(rows))) == []
    # Same identity, first copy excluded as chat: second copy of the
    # same uuid/group/kind does not resurrect it either.
    rows = [
        {"kind": "Episodic", "uuid": "dup", "group_id": "knowledge",
         "content": "chat", "source_description": "chat_user", "score": 2},
        {"kind": "Episodic", "uuid": "dup", "group_id": "knowledge",
         "content": "note", "source_description": "import", "score": 1},
    ]
    assert _knowledge(rows) == []


def test_fold_padding_past_cap_still_matches_protected_label():
    assert _fold("chat_user" + " " * 600) == "chat_user"
    assert _fold(" " * 600 + "Unknown") == "unknown"
    assert _fold("chat_bot" + "\u200b" * 600) == "chat_bot"
    assert _fold("x" * 600) != "unknown"
    assert _fold("a perfectly ordinary long name " * 40) != "unknown"


def test_knowledge_padded_protected_labels_not_delivered():
    rows = [
        {"kind": "Episodic", "uuid": "chat1", "group_id": "knowledge",
         "content": "transcript",
         "source_description": "chat_user" + " " * 600, "score": 3},
        {"kind": "Entity", "uuid": "unk1", "group_id": "knowledge",
         "name": "Unknown" + " " * 600, "summary": "mystery", "score": 2},
        {"kind": "Entity", "uuid": "ok1", "group_id": "knowledge",
         "name": "Ada", "summary": "real knowledge", "score": 1},
    ]
    assert [i["uuid"] for i in _knowledge(rows)] == ["ok1"]
