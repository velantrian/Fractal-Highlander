import asyncio

import pytest

from queries.dedupe_entities import (
    deduplicate_entities,
    fetch_entities,
    group_entities,
    main,
    mark_entity_deleted,
    merge_entity_properties,
    merge_entity_relationships,
)


def _entity(uuid, normalized="graphiti", group="personal"):
    return {"uuid": uuid, "name": "Graphiti", "normalized_name": normalized, "group_id": group}


class _Result:
    def __init__(self, records):
        self.records = records


class _FakeDriver:
    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or (lambda query, params: [])

    async def execute_query(self, query, **params):
        self.calls.append((query, params))
        return _Result(self.handler(query, params))


def test_grouping_refuses_blank_namespace_and_name():
    with pytest.raises(ValueError):
        group_entities([_entity("a", group=None), _entity("b", group=None)])
    with pytest.raises(ValueError):
        group_entities([_entity("a", normalized=""), _entity("b", normalized="")])
    with pytest.raises(ValueError):
        group_entities([_entity("a", group="  ")])
    with pytest.raises(ValueError):
        group_entities(["graphiti"])
    with pytest.raises(ValueError):
        group_entities("graphiti")
    with pytest.raises(ValueError):
        group_entities([{"uuid": "x"}])


def test_grouping_counts_repeated_uuid_once_and_rejects_identity_conflict():
    groups = group_entities([_entity("a"), _entity("a"), _entity("b")])
    assert [e["uuid"] for e in groups[("graphiti", "personal")]] == ["a", "b"]
    with pytest.raises(ValueError):
        group_entities([_entity("a"), _entity("a", group="project")])


def test_fetch_entities_skips_unusable_rows_and_duplicate_uuids():
    rows = [
        {"uuid": "a", "name": "Graphiti", "group_id": "personal"},
        {"uuid": "a", "name": "Graphiti", "group_id": "personal"},
        {"uuid": None, "name": "Graphiti", "group_id": "personal"},
        {"uuid": "b", "name": "Graphiti", "group_id": ""},
        {"uuid": "c", "name": 42, "group_id": "personal"},
        {"uuid": "d", "name": "Neo4j", "group_id": "personal"},
    ]
    driver = _FakeDriver(lambda query, params: rows)
    entities = asyncio.run(fetch_entities(driver))
    assert [e["uuid"] for e in entities] == ["a", "d"]
    assert "ORDER BY e.uuid" in driver.calls[0][0]


def test_direct_deduplicate_refuses_mutation_by_default():
    driver = _FakeDriver()
    with pytest.raises(RuntimeError, match="disabled"):
        asyncio.run(deduplicate_entities(driver, [_entity("a"), _entity("b")]))
    assert driver.calls == []


def test_merge_properties_batches_and_ignores_malformed_values():
    def handler(query, params):
        if "UNWIND" in query:
            return [
                {"uuid": "dup", "summary": ["list-summary"], "tags": ["ok", 42, None, "ok"]},
                {"uuid": "master", "summary": "real summary", "tags": "not-a-list"},
            ]
        if "SET" in query:
            return [{"updated": 1}]
        return []

    driver = _FakeDriver(handler)
    asyncio.run(merge_entity_properties(driver, ["dup", "dup"], "master", group_id="personal"))
    reads = [call for call in driver.calls if "UNWIND" in call[0]]
    assert len(reads) == 1
    assert reads[0][1]["uuids"] == ["dup", "master"]
    writes = [call for call in driver.calls if "SET" in call[0]]
    assert len(writes) == 1
    assert writes[0][1] == {"uuid": "master", "group_id": "personal", "summary": "real summary", "tags": ["ok"]}


def test_merge_relationships_excludes_pair_and_cleans_internal_edges():
    def handler(query, params):
        if "from_count" in query:
            return [{"from_count": 1, "to_count": 1}]
        if "AS moved" in query:
            return [{"moved": 0}]
        return [{"deleted": 0}]

    driver = _FakeDriver(handler)
    asyncio.run(merge_entity_relationships(driver, "dup", "master", group_id="personal"))
    queries = [" ".join(query.split()) for query, _ in driver.calls]
    assert len(queries) == 5
    queries = queries[1:]  # endpoint precheck first
    assert "target.uuid <> $to_uuid AND target.uuid <> $from_uuid" in queries[0]
    assert "source.uuid <> $to_uuid AND source.uuid <> $from_uuid" in queries[1]
    assert "-[r]-(to:Entity" in queries[2] and "DELETE r" in queries[2]
    assert "-[r]->(from)" in queries[3]
    with pytest.raises(ValueError):
        asyncio.run(merge_entity_relationships(driver, "same", "same", group_id="personal"))
    with pytest.raises(ValueError):
        asyncio.run(mark_entity_deleted(driver, "same", "same", group_id="personal"))


def test_deduplicate_counts_transferred_dropped_and_unmoved_honestly():
    def handler(query, params):
        if "UNWIND" in query:
            return [{"uuid": "b-dup", "summary": "s", "tags": ["t"]},
                    {"uuid": "a-master", "summary": "s", "tags": ["t"]}]
        if "from_count" in query:
            return [{"from_count": 1, "to_count": 1}]
        if "AS moved" in query:
            return [{"moved": 1}]
        if "AS deleted" in query:
            return [{"deleted": 1}]
        if "AS updated" in query:
            return [{"updated": 1}]
        if params.get("uuid") == "a-master":
            return []  # master has no pre-existing edges
        if "target_uuid" in query:
            return [
                {"rel_type": "REL", "target_uuid": "a-master"},
                {"rel_type": "SELF", "target_uuid": "b-dup"},
                {"rel_type": "OUT", "target_uuid": "other"},
                {"rel_type": "NOUUID", "target_uuid": None},
            ]
        if "source_uuid" in query:
            return [
                {"rel_type": "IN", "source_uuid": "a-master"},
                {"rel_type": "SELF", "source_uuid": "b-dup"},
                {"rel_type": "IN2", "source_uuid": "someone"},
            ]
        return []

    driver = _FakeDriver(handler)
    stats = asyncio.run(
        deduplicate_entities(
            driver,
            [_entity("a-master"), _entity("b-dup"), _entity("a-master")],
            allow_mutation=True,
        )
    )
    assert stats == {
        "total_entities": 2,
        "unique_groups": 1,
        "duplicates_found": 1,
        "entities_merged": 1,
        "relationships_transferred": 2,
        "relationships_collapsed": 0,
        "relationships_dropped_internal": 3,
        "relationships_unmoved": 1,
        "summaries_dropped": 0,
        "tags_dropped": 0,
        "tags_padded_dropped": 0,
    }


def test_main_rejects_non_bool_dry_run():
    with pytest.raises(TypeError):
        asyncio.run(main(dry_run="false"))
