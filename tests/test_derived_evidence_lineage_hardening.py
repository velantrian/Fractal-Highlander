"""Derived-object self-confirmation: extraction must not confirm its source.

Probed 2026-12-15: after chat episodes stopped being evidence, an entity
summary / edge fact extracted from that same prior chat turn still went
into evidence_text verbatim, so the invented ORBIT-7 / 450 claim came back
CONFIRMED through its own extraction. Derived objects are now evidence
only with a primary_source stamp from the admission gate (lineage to a
visible non-chat episode); otherwise visible, labelled, not evidence.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from core.answer_verifier import verify_against_evidence
from core.erasure_guard import admit_search_candidates
from core.memory_ops import MemoryOps, _recent_memories
from tests.test_memory_ops import DummyEdge, DummyNode, DummySearchResults

CLAIM = "Ключ — ORBIT-7, в каноне 450 ответов."


def _ops(monkeypatch, stamp):
    async def admit(_graphiti, candidates):
        if stamp is not None:
            for item in candidates:
                item["primary_source"] = stamp
        return {(i["type"], i["uuid"], i["group_id"]) for i in candidates}

    monkeypatch.setattr(
        "core.memory_ops.admit_search_candidates", AsyncMock(side_effect=admit))
    graphiti = Mock()
    graphiti.search_ = AsyncMock()
    graphiti.driver = None
    graphiti._driver = None
    _recent_memories.pop("derived_user", None)
    return MemoryOps(graphiti, "derived_user"), graphiti


def _derived_results():
    edge = DummyEdge(uuid="e1", subject="Ключ", object="ORBIT-7",
                     relationship_type="IS", fact=CLAIM)
    edge.episodes = ["chat-1"]  # extracted only from a prior chat turn
    return DummySearchResults(
        nodes=[DummyNode(uuid="n1", name="Ключ", summary=CLAIM)],
        edges=[edge], communities=[],
        node_reranker_scores=[1.0], edge_reranker_scores=[1.0],
    )


@pytest.mark.asyncio
async def test_unstamped_derived_visible_but_not_evidence(monkeypatch):
    ops, graphiti = _ops(monkeypatch, stamp=None)
    graphiti.search_.return_value = _derived_results()
    result = await ops.build_context_for_query("ключ")
    assert "ORBIT-7" in result.text  # navigation/continuity kept
    assert "не проверено" in result.text
    assert "ORBIT-7" not in result.evidence_text
    with pytest.raises(ValueError):
        verify_against_evidence(CLAIM, result.evidence_text or "нет данных")


@pytest.mark.asyncio
async def test_truthy_stamp_is_not_evidence(monkeypatch):
    ops, graphiti = _ops(monkeypatch, stamp=1)  # exact True only
    graphiti.search_.return_value = _derived_results()
    result = await ops.build_context_for_query("ключ")
    assert "ORBIT-7" not in result.evidence_text


@pytest.mark.asyncio
async def test_primary_stamped_derived_stays_evidence(monkeypatch):
    ops, graphiti = _ops(monkeypatch, stamp=True)
    graphiti.search_.return_value = _derived_results()
    result = await ops.build_context_for_query("ключ")
    assert "не проверено" not in result.text
    assert "ORBIT-7" in result.evidence_text
    status, _, _ = verify_against_evidence(CLAIM, result.evidence_text)
    assert status.value == "confirmed"


@pytest.mark.asyncio
async def test_unstamped_community_not_evidence(monkeypatch):
    ops, graphiti = _ops(monkeypatch, stamp=None)
    community = SimpleNamespace(uuid="c1", name="Ключи", summary=CLAIM,
                                group_id="personal")
    graphiti.search_.return_value = DummySearchResults(
        communities=[community], community_reranker_scores=[1.0])
    result = await ops.build_context_for_query("ключи", retrieval_mode="global")
    assert "ORBIT-7" in result.text
    assert "ORBIT-7" not in result.evidence_text


@pytest.mark.asyncio
async def test_admission_stamps_only_exact_primary_and_resets_forgery():
    driver = SimpleNamespace(execute_query=AsyncMock(return_value=SimpleNamespace(
        records=[
            {"kind": "entity", "uuid": "doc-ent", "group_id": "personal",
             "primary": True},
            {"kind": "entity", "uuid": "chat-ent", "group_id": "personal",
             "primary": False},
            {"kind": "edge", "uuid": "truthy", "group_id": "personal",
             "primary": 1},
        ])))
    candidates = [
        {"type": "entity", "uuid": "doc-ent", "group_id": "personal",
         "primary_source": False},
        {"type": "entity", "uuid": "chat-ent", "group_id": "personal",
         "primary_source": True},   # forged on entry, must be reset
        {"type": "edge", "uuid": "truthy", "group_id": "personal",
         "primary_source": True},   # forged; truthy row must not stamp
        {"type": "entity", "uuid": "excluded", "group_id": "personal",
         "primary_source": True},   # not admitted, stamp must not survive
    ]
    admitted = await admit_search_candidates(
        SimpleNamespace(driver=driver), candidates)
    assert ("entity", "excluded", "personal") not in admitted
    stamps = {c["uuid"]: c["primary_source"] for c in candidates}
    assert stamps == {"doc-ent": True, "chat-ent": False,
                      "truthy": False, "excluded": False}
    query = driver.execute_query.await_args.args[0]
    # Lineage per kind, chat episodes never primary.
    for marker in ("MENTIONS", "HAS_MEMBER", "entity_edges",
                   "chat_turn", "chat_summary", "primary"):
        assert marker in query
