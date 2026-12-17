"""Knowledge retrieval twin/forgery hardening (2026-12-15 pass).

Protected labels were compared exactly, so invisible/fullwidth/homoglyph
twins of imports/experience/chat_user/unknown slipped past the Python
re-validation; str subclasses lied via __eq__/__len__/strip; NFD/NFKC
uuid twins doubled evidence; a hanging driver hung the caller.
"""
import asyncio

import pytest

from knowledge import retrieval
from knowledge.retrieval import _search_knowledge, search_knowledge


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records
        self.kw = None

    async def execute_query(self, cypher, **kw):
        self.kw = kw
        return _Result(self.records)


class _G:
    def __init__(self, records):
        self.driver = _Driver(records)


def run_both(records, query="hello", **kw):
    return asyncio.run(
        _search_knowledge(_G(records), query, limit=kw.get("limit", 10),
                          group_id=kw.get("group_id")))


class _NoEqStr(str):
    def __eq__(self, other):
        return False

    __hash__ = str.__hash__


class _YesEqStr(str):
    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


class _LenLieStr(str):
    def __len__(self):
        return 5


class _StripLieStr(str):
    def strip(self, *args):
        return "real"

    def lower(self):
        return "real"


def test_chat_episode_twins_and_eq_lie_dropped():
    for sd in (_NoEqStr("chat_user"), "chat_user\ufe0f", "chat_user ",
               "CHAT_USER", "\uff43\uff48\uff41\uff54_user", "chat_b\u043et"):
        items, delivered = run_both([
            {"kind": "Episodic", "uuid": "c1", "group_id": "knowledge",
             "content": "secret chat", "source_description": sd, "score": 1}])
        assert items == [] and delivered == [], repr(sd)


def test_protected_group_twins_not_delivered_as_null_group():
    for gid in ("imports\ufe0f", "\uff49\uff4d\uff50\uff4f\uff52\uff54\uff53",
                "imports\u034f", "imp\u043erts", "IMP\u041eRTS",
                "experience\ufe0f", "experienc\u0435"):
        items, delivered = run_both([
            {"kind": "Entity", "uuid": "i1", "group_id": gid,
             "summary": "protected secret", "score": 1}])
        assert items == [] and delivered == [], repr(gid)
    # Exact imports still inspectable only when explicitly requested.
    items, _ = run_both(
        [{"kind": "Entity", "uuid": "i1", "group_id": "imports",
          "summary": "imported", "score": 1}], group_id="imports")
    assert [i["uuid"] for i in items] == ["i1"]
    assert items[0]["origin_class"] == "untrusted"
    # A generic dirty group keeps the established null-group contract.
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "ok1", "group_id": "know\nledge",
         "summary": "t", "score": 1}])
    assert [(i["uuid"], i["group_id"]) for i in items] == [("ok1", None)]
    assert delivered == []


def test_kind_eq_lie_not_receipted_as_episode():
    items, delivered = run_both([
        {"kind": _YesEqStr("Nope"), "uuid": "k1", "group_id": "knowledge",
         "summary": "t", "score": 1}])
    assert items == [] and delivered == []


def test_unknown_entity_twins_and_strip_lie_dropped():
    for name in ("Unknown\ufe0f", "Unkn\u200bown", "\uff35nknown",
                 _StripLieStr("Unknown"), "unknown\u034f", "unkn\u043ewn"):
        items, _ = run_both([
            {"kind": "Entity", "uuid": "u1", "group_id": "knowledge",
             "name": name, "summary": "t", "score": 1}])
        assert items == [], repr(name)


def test_uuid_len_lie_and_nfd_nfkc_twins():
    items, _ = run_both([
        {"kind": "Entity", "uuid": _LenLieStr("u" + "x" * 100_000),
         "group_id": "knowledge", "summary": "t", "score": 1}])
    assert items == []
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "caf\u00e9", "group_id": "knowledge",
         "summary": "a", "score": 2},
        {"kind": "Entity", "uuid": "cafe\u0301", "group_id": "knowledge",
         "summary": "b", "score": 1},
        {"kind": "Entity", "uuid": "\uff55\uff11", "group_id": "knowledge",
         "summary": "c", "score": 1},
        {"kind": "Entity", "uuid": "u2\ue000", "group_id": "knowledge",
         "summary": "d", "score": 1},
    ])
    assert [i["uuid"] for i in items] == ["caf\u00e9"]
    assert [d["uuid"] for d in delivered] == ["caf\u00e9"]


def test_invisible_only_query_issues_no_search():
    g = _G([])
    assert asyncio.run(search_knowledge(g, "\ufe0f\u034f\u2800")) == []
    assert g.driver.kw is None


def test_huge_int_score_nulled_not_row_dropped():
    items, _ = run_both([
        {"kind": "Entity", "uuid": "s1", "group_id": "knowledge",
         "summary": "t", "score": 10 ** 10000}])
    assert items[0]["score"] is None


def test_hanging_driver_times_out_visibly(monkeypatch):
    monkeypatch.setattr(retrieval, "_DRIVER_TIMEOUT", 0.05)

    class _HangDriver:
        async def execute_query(self, cypher, **kw):
            await asyncio.sleep(60)

    class _HangG:
        driver = _HangDriver()

    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        asyncio.run(search_knowledge(_HangG(), "hello"))
