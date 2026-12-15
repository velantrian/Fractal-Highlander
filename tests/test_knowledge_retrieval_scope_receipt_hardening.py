"""Knowledge retrieval scope/receipt/speed hardening (2026-12-15 pass).

Rows the Cypher should have excluded were delivered and receipted when the
driver returned them anyway; receipt sha was computed over Cf-stripped /
20k-truncated / fall-through text that verify recomputes differently, so
the receipt could never verify; multi-megabyte query/text and unbounded
record streams stalled the fast route.
"""
import asyncio
import time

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


def run(records, query="hello", **kw):
    return asyncio.run(search_knowledge(_G(records), query, **kw))


def run_both(records, query="hello", **kw):
    return asyncio.run(
        _search_knowledge(_G(records), query, limit=kw.get("limit", 10),
                          group_id=kw.get("group_id")))


ROWS = [
    {"kind": "Entity", "uuid": "imp1", "group_id": "imports", "summary": "imported", "score": 9},
    {"kind": "Entity", "uuid": "exp1", "group_id": "experience", "summary": "experience", "score": 8},
    {"kind": "Entity", "uuid": "per1", "group_id": "personal", "summary": "personal", "score": 7},
    {"kind": "Entity", "uuid": "nul1", "group_id": None, "summary": "null group", "score": 6},
    {"kind": "Entity", "uuid": "kno1", "group_id": "knowledge", "summary": "knowledge", "score": 5},
]


def test_scope_revalidated_in_python_not_only_cypher():
    # Default: imports/experience excluded, other groups + null by design.
    assert [o["uuid"] for o in run(ROWS)] == ["per1", "nul1", "kno1"]
    # Scoped: only the requested group speaks, null/foreign rows dropped.
    assert [o["uuid"] for o in run(ROWS, group_id="knowledge")] == ["kno1"]
    imports = run(ROWS, group_id="imports")
    assert [o["uuid"] for o in imports] == ["imp1"]
    assert imports[0]["origin_class"] == "untrusted"
    # Experience is never knowledge-searchable, even when asked explicitly.
    assert run(ROWS, group_id="experience") == []


def test_unknown_entity_and_chat_episode_rows_dropped():
    rows = [
        {"kind": "Entity", "uuid": "u1", "group_id": "knowledge",
         "name": "Unknown", "summary": "s", "score": 1},
        {"kind": "Episodic", "uuid": "u2", "group_id": "knowledge",
         "content": "chat", "source_description": "chat_user", "score": 1},
        {"kind": "Episodic", "uuid": "u3", "group_id": "knowledge",
         "content": "note", "source_description": "import", "score": 1},
    ]
    assert [o["uuid"] for o in run(rows)] == ["u3"]


def test_dirty_identity_not_delivered_or_receipted():
    rows = [
        {"kind": "Entity", "uuid": " u1 ", "group_id": "knowledge", "summary": "t", "score": 1},
        {"kind": "Entity", "uuid": "u 2", "group_id": "knowledge", "summary": "t", "score": 1},
        {"kind": "Entity", "uuid": "person\u0430l", "group_id": "knowledge", "summary": "t", "score": 1},
        {"kind": "Entity", "uuid": "ok1", "group_id": "know\nledge" + "x" * 100_000,
         "summary": "t", "score": 1},
    ]
    items, delivered = run_both(rows)
    # Dirty group renders as unknown (None, established contract) but is
    # never receipted: verify compares the stored group exactly.
    assert [(o["uuid"], o["group_id"]) for o in items] == [("ok1", None)]
    assert delivered == []
    for bad_group in (" knowledge ", "know ledge", "knowledge\u00a0", "x" * 100_000):
        with pytest.raises(ValueError):
            run([], group_id=bad_group)


def test_cross_kind_uuid_conflict_neither_copy_speaks():
    rows = [
        {"kind": "Entity", "uuid": "dup", "group_id": "knowledge", "summary": "entity", "score": 2},
        {"kind": "Episodic", "uuid": "dup", "group_id": "knowledge", "content": "episode", "score": 1},
        {"kind": "Entity", "uuid": "solo", "group_id": "knowledge", "summary": "solo", "score": 1},
    ]
    items, delivered = run_both(rows)
    assert [o["uuid"] for o in items] == ["solo"]
    assert [d["uuid"] for d in delivered] == ["solo"]


def test_receipt_only_for_exact_verify_text():
    # Whitespace-only / non-string summary: display falls through to
    # content, but delivered_text() at verify picks the summary, so no
    # receipt may attest the content sha.
    for summary in ("   ", 42):
        items, delivered = run_both([
            {"kind": "Entity", "uuid": "e1", "group_id": "knowledge",
             "summary": summary, "content": "real content", "score": 1}])
        assert items[0]["text"] == "real content"
        assert delivered == []
    # Cf characters: display strips them, receipt keeps the exact stored
    # text so the sha matches verify's recomputation.
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "e2", "group_id": "knowledge",
         "summary": "a\u200bb\u202ec", "score": 1}])
    assert items[0]["text"] == "abc"
    assert delivered[0]["raw_text"] == "a\u200bb\u202ec"
    # Over the receipt cap: shown truncated, not attested truncated.
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "e3", "group_id": "knowledge",
         "summary": "a" * 20_001, "score": 1}])
    assert len(items[0]["text"]) == 503
    assert delivered == []
    # Lone surrogate: shown cleaned, never receipted (sha cannot encode).
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "e4", "group_id": "knowledge",
         "summary": "ok\ud800text", "score": 1}])
    assert items and delivered == []


def test_records_examined_capped_and_bad_rows_isolated():
    def endless_malformed():
        while True:
            yield {"kind": "Nope", "uuid": "x"}

    started = time.monotonic()
    assert run(endless_malformed()) == []
    assert time.monotonic() - started < 5

    class Bad(dict):
        def get(self, *args):
            raise RuntimeError("boom-secret")

    def dying():
        yield {"kind": "Entity", "uuid": "ok", "group_id": "knowledge",
               "summary": "ok", "score": 1}
        raise RuntimeError("stream died")

    assert [o["uuid"] for o in run([Bad(), {"kind": "Entity", "uuid": "ok2",
            "group_id": "knowledge", "summary": "ok", "score": 1}])] == ["ok2"]
    assert [o["uuid"] for o in run(dying())] == ["ok"]


def test_items_capped_at_effective_limit():
    rows = [{"kind": "Entity", "uuid": f"u{i}", "group_id": "knowledge",
             "summary": "t", "score": 1} for i in range(60)]
    assert len(run(rows, limit=10)) == 10
    assert len(run(rows, limit=10**30)) == 50


def test_huge_query_and_text_scans_bounded():
    g = _G([])
    started = time.monotonic()
    assert asyncio.run(search_knowledge(g, " " * 20_000_000 + "hello")) == []
    assert g.driver.kw is None  # term beyond the scan head: no search issued
    assert time.monotonic() - started < 5

    started = time.monotonic()
    items, delivered = run_both([
        {"kind": "Entity", "uuid": "big", "group_id": "knowledge",
         "summary": "a" * 20_000_000, "score": 1}])
    assert len(items[0]["text"]) == 503 and delivered == []
    assert time.monotonic() - started < 5
    # Visible text behind a huge invisible prefix is honestly dropped.
    assert run([{"kind": "Entity", "uuid": "hid", "group_id": "knowledge",
                 "summary": " " * 200_000 + "secret", "score": 1}]) == []
