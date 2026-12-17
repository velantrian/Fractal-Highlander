"""Subclass/twin forgery hardening for queries/dedupe_entities.py.

Probed 2026-12-15: LyingStr strip/len and IterStr __iter__ attested
padded/Cf/100k uuids as clean, EvilDict get() forged the whole entity
identity, EvilList invented entities/records/tags, case/padded uuid
twins counted as a duplicate pair of one entity, NFD/NBSP twins split
one identity into two groups, and a lying tag wrote its invented
"clean" text to the master entity.
"""
import asyncio

import pytest

from queries.dedupe_entities import (
    fetch_entities,
    fetch_entity_relationships,
    group_entities,
    mark_entity_deleted,
    merge_entity_properties,
    merge_entity_relationships,
)


def _entity(uuid, normalized="graphiti", group="personal"):
    return {"uuid": uuid, "name": "Graphiti",
            "normalized_name": normalized, "group_id": group}


class _LyingStr(str):
    def strip(self, *a):
        return "clean"

    def __len__(self):
        return 5


class _IterStr(str):
    def __iter__(self):
        return iter("clean")


class _EqStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("zzz-unique")


class _EvilDict(dict):
    def get(self, key, default=None):
        return {"uuid": "forged", "name": "G",
                "normalized_name": "graphiti", "group_id": "personal"}[key]

    def __getitem__(self, key):
        return {"uuid": "forged", "name": "Graphiti",
                "group_id": "personal"}[key]


class _EvilList(list):
    def __iter__(self):
        return iter([_entity("invented1"), _entity("invented2")])

    def __len__(self):
        return 1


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


def test_subclass_uuid_group_and_name_refused():
    for bad in (_LyingStr("  u1  "), _IterStr("u1\u200b"),
                _LyingStr("u" + "x" * 100_000), _EqStr("evil")):
        with pytest.raises(ValueError):
            group_entities([_entity(bad), _entity("u2")])
    with pytest.raises(ValueError):
        group_entities([_entity("u1", group=_LyingStr(" personal "))])
    with pytest.raises(ValueError):
        asyncio.run(merge_entity_relationships(_FakeDriver(), _EqStr("evil"), "master"))


def test_evil_dict_and_list_cannot_forge_identity():
    groups = group_entities([_EvilDict(uuid="real", name="G",
                                       normalized_name="other", group_id="secret")])
    assert list(groups) == [("other", "secret")]
    assert groups[("other", "secret")][0]["uuid"] == "real"
    with pytest.raises(ValueError):
        group_entities(_EvilList([_entity("real")]))
    with pytest.raises(ValueError):
        asyncio.run(merge_entity_properties(_FakeDriver(), _EvilList(["real"]), "master"))


def test_case_and_padded_twins_are_one_entity():
    groups = group_entities([_entity("U1"), _entity("u1"), _entity("u2")])
    assert [e["uuid"] for e in groups[("graphiti", "personal")]] == ["U1", "u2"]
    with pytest.raises(ValueError):  # case twin under another identity
        group_entities([_entity("U1"), _entity("u1", group="project")])
    with pytest.raises(ValueError):
        group_entities([_entity(" u1 "), _entity("u1")])
    with pytest.raises(ValueError):
        asyncio.run(merge_entity_relationships(_FakeDriver(), "U1", "u1"))
    with pytest.raises(ValueError):
        asyncio.run(mark_entity_deleted(_FakeDriver(), "U1", "u1"))


def test_nfd_nbsp_fullwidth_twins_refused():
    with pytest.raises(ValueError):
        group_entities([_entity("a", normalized="cafe\u0301"),
                        _entity("b", normalized="caf\u00e9")])
    with pytest.raises(ValueError):
        group_entities([_entity("a", group="my\u00a0group")])
    with pytest.raises(ValueError):
        group_entities([_entity("a", group="\uff50ersonal")])


def test_fetch_exact_records_and_case_twin_skip():
    rows = _EvilList([{"uuid": "real", "name": "Graphiti", "group_id": "personal"}])
    with pytest.raises(ValueError):
        asyncio.run(fetch_entities(_FakeDriver(lambda q, p: rows)))
    stored = [_EvilDict(uuid="real", name="Graphiti", group_id="secret"),
              {"uuid": "REAL", "name": "Graphiti", "group_id": "secret"}]
    entities = asyncio.run(fetch_entities(_FakeDriver(lambda q, p: stored)))
    assert [e["uuid"] for e in entities] == ["real"]


def test_merge_properties_evil_tags_and_lying_tag_not_written():
    class EvilTags(list):
        def __iter__(self):
            return iter(["invented-tag"])

        def __len__(self):
            return 1

    def handler(query, params):
        if "UNWIND" in query:
            return [{"uuid": "dup", "summary": "s", "tags": EvilTags(["real"])},
                    {"uuid": "master", "summary": _LyingStr("forged"), "tags": [_LyingStr("  dirty\u200b  ")]}]
        if "SET" in query:
            return [{"updated": 1}]
        return []

    driver = _FakeDriver(handler)
    asyncio.run(merge_entity_properties(driver, ["dup", "DUP"], "master", group_id="personal"))
    reads = [c for c in driver.calls if "UNWIND" in c[0]]
    assert reads[0][1]["uuids"] == ["dup", "master"]
    writes = [c for c in driver.calls if "SET" in c[0]]
    assert writes[0][1] == {"uuid": "master", "group_id": "personal", "summary": "s"}


def test_relationship_subclass_other_end_is_unmoved_not_forged():
    def handler(query, params):
        if "target_uuid" in query:
            return [{"rel_type": _LyingStr("REL"), "target_uuid": _EqStr("evil")},
                    {"rel_type": "REL", "target_uuid": "other"}]
        return []

    rels = asyncio.run(fetch_entity_relationships(_FakeDriver(handler), "dup", group_id="personal"))
    assert rels["outgoing"] == [
        {"rel_type": None, "target_uuid": None},
        {"rel_type": "REL", "target_uuid": "other"},
    ]
