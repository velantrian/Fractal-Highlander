"""Integrity/attestation fail-closed: receipts, persist outcomes, memory_ops.

Probed 2026-12-16 (Gemini curator slice): issue_read_receipt silently
attested a subset (invalid/duplicate/over-cap items dropped, no flag) and
a list/tuple subclass __iter__ invented items/ids over empty storage;
persist_outcomes attested verdicts its own chunk counters refuted
("persisted" beside failed chunks, "failed" with every chunk added);
memory_ops rendered a partial context line that source_ids/evidence did
not cover, silently capped result buckets at 2500, and retained exact
RAW_TEXT in candidates after admission. The atomic membership binding
(source_ids/types/groups/sha256s in SOURCES_STILL_HOLD) is covered by
test_read_receipts_atomic_membership_hardening.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core import persist_outcomes as p
from core import read_receipts as rr
from core.erasure_guard import RAW_TEXT
from core.memory_ops import MemoryOps
from tests.helpers.erasure import mock_admission  # noqa: F401


def _stamps():
    now = datetime.now(timezone.utc)
    return {"issued_at": (now - timedelta(seconds=60)).isoformat(),
            "expires_at": (now + timedelta(seconds=3540)).isoformat()}


# --- read_receipts -----------------------------------------------------

class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self):
        self.params = []

    async def execute_query(self, cypher, **params):
        self.params.append(params)
        if "CREATE" in cypher:
            return _Res([{"revision": 1}])
        if "MATCH (r:FractalReadReceipt" in cypher:
            return _Res([{"u": "owner", "rev": 0, "expired": False, **_stamps(), "s": json.dumps(
                [{"type": "Episodic", "uuid": "u1", "group_id": "g1",
                  "sha256": rr.sha("hello")}])}])
        if "MATCH (n:Episodic)" in cypher:
            return _Res([{"uuid": "u1", "type": "Episodic", "g": "g1",
                          "s": "hello", "c": None, "name": None, "visible": True}])
        return _Res([])


class _G:
    def __init__(self):
        self.driver = _Driver()


def _item(uuid, text="hello"):
    return {"type": "episode", "uuid": uuid, "group_id": "g1", "raw_text": text}


def test_issue_partial_attestation_is_explicit():
    g = _G()
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="t",
        items=[_item("u1"), {"type": "bad"}, _item("u1", "second"), "junk"]))
    assert out["partial"] is True
    assert out["attested_sources"] == 1 and out["requested_sources"] == 4
    assert g.driver.params[0]["partial"] is True
    assert g.driver.params[0]["requested_sources"] == 4

    g = _G()
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="t",
        items=[_item(f"u{i}") for i in range(60)]))
    assert out["partial"] is True and out["attested_sources"] == 50
    assert out["requested_sources"] == 60

    out = asyncio.run(rr.issue_read_receipt(
        _G(), user_id="owner", tool="t", items=[_item("u1"), _item("u2")]))
    assert out["partial"] is False
    assert out["attested_sources"] == out["requested_sources"] == 2


def test_issue_and_verify_list_subclass_cannot_invent():
    class Invent(list):
        def __iter__(self):
            yield _item("forged1")

    class InventTuple(tuple):
        def __iter__(self):
            yield _item("forged2")

    assert asyncio.run(rr.issue_read_receipt(
        _G(), user_id="owner", tool="t", items=Invent())) is None
    assert asyncio.run(rr.issue_read_receipt(
        _G(), user_id="owner", tool="t", items=InventTuple())) is None
    # Stored items are still read: subclass storage is real delivery.
    out = asyncio.run(rr.issue_read_receipt(
        _G(), user_id="owner", tool="t", items=Invent([_item("u1")])))
    assert [s["uuid"] for s in out["sources"]] == ["u1"]
    assert out["partial"] is False

    class InventIds(list):
        def __iter__(self):
            yield "u1"

    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(), user_id="owner", receipt_id="r1", source_ids=InventIds()))
    assert exc.value.code == "bad_request"
    verified = asyncio.run(rr.verify_read_receipt(
        _G(), user_id="owner", receipt_id="r1", source_ids=InventIds(["u1"])))
    assert verified.source_ids == ("u1",)


# --- persist_outcomes --------------------------------------------------

@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


_FULL = {"chunks": 3, "added": 3, "skipped_existing": 0,
         "skipped_claim_held": 0, "unconfirmed_existing": 0,
         "unconfirmed_writes": 0, "failed_chunks": 0, "degraded_chunks": 0}


@pytest.mark.parametrize("outcome", [
    {"status": "persisted", "chunks": {"chunks": 3, "added": 1, "failed_chunks": 2}},
    {"status": "persisted", "chunks": {"chunks": 0, "added": 0}},
    {"status": "persisted", "chunks": {"chunks": 2, "added": 2, "degraded_chunks": 1}},
    {"status": "persisted", "chunks": {"chunks": 2, "added": 1, "unconfirmed_writes": 1}},
    {"status": "persisted", "chunks": {**_FULL, "added": 2}},  # full, incomplete
    {"status": "persisted", "chunks": {"chunks": 3, "added": 3}},  # subset
    {"status": "failed", "chunks": {"chunks": 2, "added": 2, "failed_chunks": 0}},
    {"status": "failed", "chunks": {"chunks": 3, "added": 0, "skipped_claim_held": 2}},
    {"status": "partial", "chunks": {**_FULL, "chunks": 2, "added": 2}},
    {"status": "partial", "chunks": {"chunks": 2, "added": 2}},
    {"status": "partial", "chunks": {"chunks": 0}},
    {"status": "partial", "chunks": {"chunks": 3, "added": 0, "failed_chunks": 3}},
    {"status": "unconfirmed", "chunks": {"chunks": 2, "added": 1, "failed_chunks": 1}},
    {"status": "unconfirmed", "chunks": {"chunks": 0}},
])
def test_contradictory_verdicts_refused(outcome):
    assert not p.record("doc:1", outcome, user_id="u1")
    assert p.get("doc:1", user_id="u1") is None


@pytest.mark.parametrize("outcome", [
    {"status": "persisted", "chunks": dict(_FULL)},
    {"status": "partial", "chunks": {"chunks": 3, "added": 2, "failed_chunks": 1}},
    {"status": "partial", "chunks": {"chunks": 3, "added": 1}},
    {"status": "failed", "chunks": {"chunks": 0, "added": 0}},
    {"status": "failed", "chunks": {"chunks": 3, "added": 0, "failed_chunks": 3}},
    {"status": "unconfirmed", "chunks": {"chunks": 3, "added": 1,
                                        "skipped_claim_held": 2}},
    {"status": "unknown", "chunks": {"chunks": 3, "added": 1, "failed_chunks": 2}},
    {"status": "partial", "episode_uuid": "ep1", "error": "boom"},
])
def test_honest_verdicts_still_record(outcome):
    assert p.record("doc:1", outcome, user_id="u1")
    assert p.get("doc:1", user_id="u1")["status"] == outcome["status"]


# --- memory_ops --------------------------------------------------------

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(**kw):
    data = dict(episodes=[], nodes=[], edges=[], communities=[],
                episode_reranker_scores=[], node_reranker_scores=[],
                edge_reranker_scores=[], community_reranker_scores=[])
    data.update(kw)
    return _Obj(**data)


def _episode(uuid="ep1", content="hello memory", group="personal"):
    return _Obj(uuid=uuid, content=content, name="E", group_id=group,
                episode_kind="", source_description="x", created_at=None)


def _ops(result):
    graphiti = Mock()
    graphiti.search_ = AsyncMock(return_value=result)
    return MemoryOps(graphiti, "owner")


@pytest.mark.asyncio
async def test_partial_context_line_never_rendered_unattested(monkeypatch):
    monkeypatch.setattr(mo, "record_recall", AsyncMock())
    ops = _ops(_res(episodes=[_episode(content="Very long content " * 100)],
                    episode_reranker_scores=[0.9]))
    ctx = await ops.build_context_for_query(
        "q", scopes=["personal"], max_tokens=100)
    assert "Very long content" not in ctx.text  # no cut fragment shown
    assert ctx.truncated is True
    assert "[Контекст обрезан" in ctx.text
    assert ctx.source_ids == [] and ctx.evidence_text == ""

    ops = _ops(_res(episodes=[_episode()], episode_reranker_scores=[0.9]))
    ctx = await ops.build_context_for_query("q", scopes=["personal"])
    assert "hello memory" in ctx.text and ctx.truncated is False
    assert ctx.source_ids == ["ep1"] and "hello memory" in ctx.evidence_text


@pytest.mark.asyncio
async def test_bucket_cap_is_flagged_truncated():
    episodes = [_episode(uuid=f"ep{i}", content=f"content {i}")
                for i in range(3000)]
    result = await _ops(_res(
        episodes=episodes, episode_reranker_scores=[0.5] * 3000)
    ).search_memory("q", scopes=["personal"], limit=10)
    assert len(result.episodes) == 10 and result.truncated is True

    result = await _ops(_res(
        episodes=[_episode()], episode_reranker_scores=[0.9])
    ).search_memory("q", scopes=["personal"])
    assert result.truncated is False


@pytest.mark.asyncio
async def test_raw_text_not_retained_after_admission(monkeypatch):
    captured = []

    async def admit(_graphiti, candidates):
        captured.extend(candidates)
        return {(i["type"], i["uuid"], i["group_id"]) for i in candidates}

    monkeypatch.setattr(mo, "admit_search_candidates",
                        AsyncMock(side_effect=admit))
    result = await _ops(_res(
        episodes=[_episode(content="A" * 900_000)],
        episode_reranker_scores=[0.9])).search_memory(
            "q", scopes=["personal"])
    assert len(result.episodes[0]["content"]) == 8000
    assert captured and all(RAW_TEXT not in item for item in captured)


@pytest.mark.asyncio
async def test_raw_total_budget_drops_and_flags(monkeypatch):
    monkeypatch.setattr(mo, "_MAX_RAW_TOTAL_CHARS", 1000)
    episodes = [_episode(uuid=f"ep{i}", content="B" * 600)
                for i in range(3)]
    result = await _ops(_res(
        episodes=episodes, episode_reranker_scores=[0.9, 0.8, 0.7])
    ).search_memory("q", scopes=["personal"], limit=10)
    assert [e["uuid"] for e in result.episodes] == ["ep0"]
    assert result.truncated is True
