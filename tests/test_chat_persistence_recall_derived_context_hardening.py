"""Chat persistence recall-derived context-hash hardening.

finalize_chat_episode already refused the mirror contradiction
(recall_derived=False carrying sources/context hash), but the forward
direction attested recall that never happened: recall_derived=True
with recall_context_sha256=None, or with the empty-context digest
sha256(b""), finalized and wrote the claim to the graph. The honest
producer (context_guard.recall_guard_fields) sets derived only over
a real non-empty context digest; source ids may legitimately be []
(inert/over-cap filtering), so only the hash is mandatory.
Fake driver only.
"""
import asyncio
import hashlib

import pytest

from core import chat_persistence as cp

EMPTY = hashlib.sha256(b"").hexdigest()


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def run(coro):
    return asyncio.run(coro)


def _meta(**over):
    meta = {
        "episode_kind": "chat_turn", "conversation_id": "c1",
        "turn_index": 1, "is_correction": False, "summarized": False,
        "recall_derived": True, "recall_context_sha256": "a" * 64,
        "recall_query_sha256": None, "recall_source_ids": ["src1"],
        "recall_guard_authoritative": False,
    }
    meta.update(over)
    return meta


def _finalize(g, meta):
    return run(cp.finalize_chat_episode(
        g, episode_uuid="ep1", user_id="u1", group_id="g1",
        expected_state=(0, False), metadata=meta))


@pytest.mark.parametrize("over", [
    {"recall_context_sha256": None, "recall_source_ids": []},
    {"recall_context_sha256": None},
    {"recall_context_sha256": EMPTY},
    {"recall_context_sha256": EMPTY, "recall_source_ids": []},
])
def test_derived_without_real_context_hash_refused_before_write(over):
    g = _G([{"uuid": "ep1"}])
    with pytest.raises(ValueError):
        _finalize(g, _meta(**over))
    assert g.driver.calls == []


@pytest.mark.parametrize("over", [
    # Producer-legal: ids filtered away, real context digest remains.
    {"recall_source_ids": []},
    {},
    {"recall_query_sha256": "b" * 64},
    # Not derived, query hash alone stays allowed.
    {"recall_derived": False, "recall_context_sha256": None,
     "recall_query_sha256": "b" * 64, "recall_source_ids": []},
])
def test_honest_recall_shapes_still_finalize(over):
    g = _G([{"uuid": "ep1"}])
    _finalize(g, _meta(**over))
    assert g.driver.calls


@pytest.mark.parametrize("receipt", [None, "recalled"])
def test_metadata_of_the_real_producer_is_accepted(receipt):
    """The writer and the contract must agree: every live turn uses this pair."""
    from core.context_guard import build_context_receipt, recall_guard_fields
    from core.types import ContextResult

    if receipt:
        context = ContextResult(
            text="Mira keeps it in the cabinet.", token_estimate=8,
            sources={"episodes": 1}, source_ids=["src1"])
        receipt = build_context_receipt(
            query="where?", context=context, requested_mode="auto",
            effective_mode="auto", reason="test", status="OK", max_tokens=100)
    fields = recall_guard_fields(receipt)
    assert fields["recall_derived"] is bool(receipt)
    base = {k: v for k, v in _meta().items() if not k.startswith("recall_")}
    g = _G([{"uuid": "ep1"}])
    _finalize(g, {**base, **fields})
    written = g.driver.calls[-1][1]["metadata"]
    assert {k: written[k] for k in fields} == fields


@pytest.mark.parametrize("over", [
    {"recall_source_ids_truncated": 1},
    {"recall_source_ids_truncated": None},
    {"recall_source_ids_truncated": True, "recall_derived": False,
     "recall_context_sha256": None, "recall_source_ids": []},
    {"unknown_key": False},
])
def test_truncation_flag_is_validated_and_other_extra_keys_stay_refused(over):
    g = _G([{"uuid": "ep1"}])
    with pytest.raises(ValueError):
        _finalize(g, _meta(**over))
    assert g.driver.calls == []
