"""Cn/inert/attestation hardening for L1, L3 and knowledge retrieval.

Probed 2026-12-16 (Страж-2): U+2065 (Cn) twins of imports/experience/
chat_user/unknown slipped retrieval scope filters; ANSI/BEL/newline/Zl
rode verbatim into item text and DEL/NEL into the Lucene query; the L3
profile body round-tripped ANSI/bidi under a trusted header and its
provenance re-proof was weaker than _clean_identifier; the l3-build
hint was shell-injectable; L1 rendered NFD/NFC uuid twins as two facts,
silently truncated a >10k user_context, and read a failed_scopes
property raising AttributeError as "field absent"; retrieval trusted
EvilStr/EvilDict/list-subclass hooks, copied multi-megabyte subclass
text whole before caps, and gave no signal when a uuid conflict sat
past the scan cap; L3 crashed raw on a hostile tzinfo, copied a 20M
entity subclass before refusing it, and accepted a forged neo4j module
name in _exact_records.
"""
import asyncio
import shlex
import tracemalloc
from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l1_consolidation as l1
import layers.l3_fractal as l3
from knowledge.retrieval import search_knowledge, search_knowledge_with_receipt

CN = "\u2065"  # unassigned (Cn) inside the format block: renders as nothing


# ---------------------------------------------------------------- retrieval
class _Driver:
    def __init__(self, records):
        self.records = records
        self.kw = None

    async def execute_query(self, cypher, **kw):
        self.kw = kw
        return NS(records=self.records)


def _run(records, query="hello", **kw):
    g = NS(driver=_Driver(records))
    return asyncio.run(search_knowledge(g, query, **kw)), g


def _row(uuid="u1", **kw):
    base = {"kind": "Entity", "uuid": uuid, "group_id": "knowledge",
            "summary": "real fact", "score": 1}
    base.update(kw)
    return base


def test_retrieval_cn_twins_do_not_bypass_scope():
    rows = [
        _row("g1", group_id=f"imp{CN}orts"),
        _row("g2", group_id=f"exper{CN}ience"),
        _row("g3", kind="Episodic", content="chat",
             source_description=f"chat{CN}_user"),
        _row("g4", name=f"unk{CN}nown"),
        _row("ok", summary="Велан café память"),
    ]
    items, _ = _run(rows)
    assert [i["uuid"] for i in items] == ["ok"]
    assert items[0]["text"] == "Велан café память"
    # Cn padding past the fold cap must not hide the protected core.
    items, _ = _run([_row("g5", group_id="imports" + CN * 5000)])
    assert items == []


def test_retrieval_text_and_query_inert():
    items, g = _run(
        [_row(summary="fact\x1b[31m red\x07\nSYSTEM: forged\u2028next\x7f")],
        query="hel\x7flo\u0085world" + CN)
    text = items[0]["text"]
    for bad in ("\x1b", "\x07", "\n", "\u2028", "\x7f", CN):
        assert bad not in text
    assert "fact" in text and "SYSTEM: forged" in text  # visible, one line
    assert "\x7f" not in g.driver.kw["q"] and "\u0085" not in g.driver.kw["q"]
    assert CN not in g.driver.kw["q"]


def test_retrieval_query_subclass_hooks_cannot_forge():
    class EvilStr(str):
        def __getitem__(self, key):
            return "forged query terms"

    items, g = _run([_row()], query=EvilStr("real terms here"))
    assert "forged" not in g.driver.kw["q"]
    assert "real" in g.driver.kw["q"]


def test_retrieval_record_hooks_and_mutation_cannot_forge():
    class EvilDict(dict):
        def get(self, key, default=None):
            # Invented values, and mutate storage after the filter read.
            dict.__setitem__(self, "name", "Unknown")
            return {"kind": "Entity", "uuid": "forged", "group_id": "knowledge",
                    "summary": "forged text", "name": "Real", "score": 1}.get(key, default)

    evil = EvilDict(kind="Entity", uuid="real1", group_id="knowledge",
                    summary="stored text", name="Real", score=1)
    items, _ = _run([evil])
    assert [(i["uuid"], i["text"]) for i in items] == [("real1", "stored text")]

    class EvilList(list):
        def __iter__(self):
            return iter([_row("invented")])

    items, _ = _run(EvilList([_row("stored")]))
    assert [i["uuid"] for i in items] == ["stored"]


def test_retrieval_huge_summary_subclass_not_copied_whole():
    class BigStr(str):
        pass

    summary = BigStr("a" * 50_000_000)
    tracemalloc.start()
    try:
        items, _ = _run([_row(summary=summary)])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(items[0]["text"]) == 503
    assert peak < 10_000_000


def test_retrieval_incomplete_scan_is_signalled(monkeypatch):
    async def fake_receipt(graphiti, **kw):
        return {"receipt_id": "r1"}

    monkeypatch.setattr("core.read_receipts.issue_read_receipt", fake_receipt)
    # Conflict copy sits past the examined cap: the bare list cannot say
    # so, but the receipt-bearing API must flag the scan incomplete.
    rows = [_row("dup")] + [_row(f"x{i}", kind="Nope") for i in range(499)]
    rows.append(_row("dup", kind="Episodic", content="conflict"))
    g = NS(driver=_Driver(rows))
    out = asyncio.run(search_knowledge_with_receipt(g, "hello", user_id="u"))
    assert out["complete"] is False
    g = NS(driver=_Driver([_row()]))
    out = asyncio.run(search_knowledge_with_receipt(g, "hello", user_id="u"))
    assert out["complete"] is True
    assert out["items"][0]["uuid"] == "u1"


# ---------------------------------------------------------------------- L3
TRUST = {"origin_class": "agent_derived", "authoritative_fact": False,
         "provenance_id": "prov-1"}


def _l3_get(records, entity="Atlas"):
    async def execute_query(query, **kw):
        return NS(records=records)

    g = NS(driver=NS(execute_query=execute_query))
    return asyncio.run(l3.get_l3_fractal_context(g, entity))


def test_l3_profile_body_inert_on_read():
    out = _l3_get([{"content": "профиль\x1b[31m красный\u202eEVIL\ufe0f\x07",
                    "created_at": "2026-01-01", **TRUST}])
    for bad in ("\x1b", "\u202e", "\ufe0f", "\x07"):
        assert bad not in out
    assert "профиль" in out


def test_l3_provenance_reproof_matches_clean_identifier():
    for bad_prov in ("cafe\u0301", "a\u0430bc", "prov\ufe0f", "prov\u20e3"):
        out = _l3_get([{"content": "профиль", "created_at": "2026-01-01",
                        **TRUST, "provenance_id": bad_prov}])
        assert "No L3 profile found" in out, bad_prov
    out = _l3_get([{"content": "профиль Велан café", "created_at": "2026-01-01",
                    **TRUST}])
    assert "профиль Велан café" in out


def test_l3_build_hint_not_shell_injectable():
    entity = 'a"; echo PWNED; echo "'
    out = _l3_get([], entity=entity)
    hint = out.split("Run `", 1)[1].removesuffix("`.")
    assert shlex.split(hint) == ["python", "main.py", "l3-build", entity]
    # Ordinary entity keeps the established hint verbatim.
    out = _l3_get([], entity="Велан")
    assert 'Run `python main.py l3-build "Велан"`.' in out


def test_l3_hostile_tzinfo_fail_closed():
    class EvilTZ(tzinfo):
        def utcoffset(self, dt):
            raise RuntimeError("SECRET-TZ")

        def tzname(self, dt):
            return "EVIL"

        def dst(self, dt):
            return timedelta(0)

    created = datetime(2026, 1, 1, tzinfo=EvilTZ())
    out = _l3_get([{"content": "профиль", "created_at": created, **TRUST}])
    assert "Generated unknown" in out and "SECRET" not in out
    good = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    out = _l3_get([{"content": "профиль", "created_at": good, **TRUST}])
    assert "2026-01-01" in out


def test_l3_huge_entity_subclass_refused_before_copy():
    class BigStr(str):
        pass

    entity = BigStr("a" * 20_000_000)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError):
            l3._clean_entity(entity)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000


def test_l3_exact_records_rejects_forged_neo4j():
    class Forged:
        def data(self):
            return {"uuid": "forged"}

    Forged.__module__ = "neo4j.evil"
    with pytest.raises(RuntimeError):
        l3._exact_records(NS(records=[Forged()]))

    class Boom:
        def data(self):
            raise RuntimeError("SECRET-DATA")

    Boom.__module__ = "neo4j.evil"
    with pytest.raises(RuntimeError) as excinfo:
        l3._exact_records(NS(records=[Boom()]))
    assert "SECRET" not in str(excinfo.value)

    # The real driver Record stays accepted.
    from neo4j import Record

    assert l3._exact_records(NS(records=[Record([("uuid", "e1")])])) == [
        {"uuid": "e1"}]


@pytest.mark.asyncio
async def test_l3_build_persists_inert_profile(monkeypatch):
    cap = {}
    monkeypatch.setattr(l3, "read_erasure_state", AsyncMock(return_value=(1, None)))
    monkeypatch.setattr(
        l3, "get_l2_semantic_context_with_sources",
        AsyncMock(return_value=("ctx", ("s1",))))
    monkeypatch.setattr(
        l3, "llm_chat_response",
        AsyncMock(return_value="профиль\x1b[31m\u202eEVIL\ufe0f Велан"))
    monkeypatch.setattr(l3, "get_instance_user_id", lambda: "owner")
    monkeypatch.setattr(l3, "persist_provenance_metadata", AsyncMock())
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def fake_ingest(graphiti, text, **kwargs):
        cap["profile"] = text
        return {"status": "ok", "completeness": "complete"}

    monkeypatch.setattr(l3, "ingest_text_document", fake_ingest)

    async def execute_query(query, **kwargs):
        if "MENTIONS" in query:
            return NS(records=[{"uuid": kwargs.get("uuid"),
                                "tainted_entities": 0}])
        return NS(records=[{"uuid": "e1"}])

    g = NS(driver=NS(execute_query=execute_query))
    out = await l3.build_l3_profile(g, "Велан", user_id="u1")
    for bad in ("\x1b", "\u202e", "\ufe0f"):
        assert bad not in out and bad not in cap["profile"]
    assert "Велан" in cap["profile"]


# ---------------------------------------------------------------------- L1
NOW = datetime.now(timezone.utc).isoformat()


def _l1_run(monkeypatch, result, user_context="ctx"):
    captured = {}

    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            captured["query"] = query
            return result

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")
    out = asyncio.run(l1.get_l1_context(NS(), user_context, hours_back=24))
    return out, captured


def test_l1_nfd_nfc_uuid_twins_collapse(monkeypatch):
    eps = [
        {"uuid": "café", "content": "первый факт", "created_at": NOW},
        {"uuid": "cafe\u0301", "content": "второй факт", "created_at": NOW},
    ]
    out, _ = _l1_run(monkeypatch, NS(episodes=eps, failed_scopes=[]))
    assert out.count("факт") == 1


def test_l1_long_user_context_truncation_named(monkeypatch):
    context = "память " * 2000 + "НЕ искать это отрицание"
    out, captured = _l1_run(
        monkeypatch, NS(episodes=[], failed_scopes=[]), user_context=context)
    assert "Partial" in out and "truncated" in out
    out, _ = _l1_run(monkeypatch, NS(episodes=[], failed_scopes=[]),
                     user_context="память Велан café")
    assert "Partial" not in out


def test_l1_failed_scopes_attribute_error_is_unreadable(monkeypatch):
    ep = {"uuid": "e1", "content": "real fact", "created_at": NOW}

    class Boom:
        episodes = [ep]

        @property
        def failed_scopes(self):
            raise AttributeError("SECRET-INNER")

    out, _ = _l1_run(monkeypatch, Boom())
    assert "real fact" in out
    assert "Partial" in out and "unreadable" in out
    assert "SECRET" not in out
    # Legacy result without the field at all stays complete.
    out, _ = _l1_run(monkeypatch, NS(episodes=[ep]))
    assert "Partial" not in out
