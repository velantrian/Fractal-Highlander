"""Skeleton twins in chat_persistence + ingest_atomicity (probed 2026-12-16).

Exact dedupe/self-guards let l1/I1, O0/00, ace/all-Cyrillic асе, log1/logl,
B1/В1, H1/Н1, Personal/personal, data_o/data_0 attest as two turns, two
summary/recall sources, a summary marking its own twin, a complete window
of twin uuids, parallel turn counters and parallel ingest claims.
Same registries as access_gate/memory_ops/persist_outcomes: cross-script
homoglyphs (upper folded before casefold) + casefold + l/i->1, o->0.
S/5, Z/2, B/8, rn/m, cl/d stay distinct; a single twin-shaped id stays
valid; stored spellings/claim_key stay verbatim -- only the dedupe /
counter / claim skeleton key folds.
"""
import asyncio

import pytest

from core import chat_persistence as cp
from core import ingest_atomicity as ia
from core.read_receipts import VerifiedReceipt

TWINS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("log1", "logl"),
    ("B1", "В1"), ("H1", "Н1"), ("Personal", "personal"),
    ("data_o", "data_0"),
]
HONEST = [("s5", "55"), ("z2", "22"), ("B8", "88"), ("rn", "m"), ("cl", "d")]


def run(coro):
    return asyncio.run(coro)


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, handler):
        self.calls = []

        outer = self

        class Driver:
            async def execute_query(self, query, **params):
                outer.calls.append((query, params))
                return _Res(handler(query, params))

        self.driver = Driver()

    def params_with(self, needle):
        return [p for q, p in self.calls if needle in q]


def _turn_meta(recall):
    return {
        "episode_kind": "chat_turn", "conversation_id": "conv-9",
        "turn_index": 3, "is_correction": False, "summarized": False,
        "recall_derived": bool(recall),
        "recall_context_sha256": "a" * 64 if recall else None,
        "recall_query_sha256": None, "recall_source_ids": list(recall),
        "recall_guard_authoritative": False,
    }


def _summary_meta(sources):
    return {
        "episode_kind": "chat_summary", "conversation_id": "conv-9",
        "covers_turns": "1-10", "summarized_turns": list(sources),
        "provenance_id": "prov-9", "provenance_activity": "act-9",
        "provenance_agent": "agent-9", "payload_sha256": "b" * 64,
        "derived_source_ids": list(sources),
    }


def _finalize_chat(episode, meta):
    g = _G(lambda q, p: [{"uuid": p["uuid"]}] if "metadata" in p else [])
    return run(cp.finalize_chat_episode(
        g, episode_uuid=episode, user_id="owner", group_id="personal",
        expected_state=(0, False), metadata=meta))


# ------------------------------------------------------------------ level 1
@pytest.mark.parametrize("a,b", TWINS)
def test_mark_twin_turns_refused(a, b):
    g = _G(lambda q, p: [{"updated": len(p.get("turn_uuids", []))}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(g, turn_uuids=[a, b], summary_uuid="summary-9"))
    assert not g.params_with("turn_uuids")


@pytest.mark.parametrize("a,b", TWINS)
def test_mark_summary_twin_of_turn_refused(a, b):
    g = _G(lambda q, p: [{"updated": len(p.get("turn_uuids", []))}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(g, turn_uuids=[a], summary_uuid=b))
    assert not g.params_with("turn_uuids")


@pytest.mark.parametrize("a,b", TWINS)
def test_fetch_window_twin_uuids_incomplete(a, b):
    rows = [{"uuid": a, "content": "one", "turn_index": 1},
            {"uuid": b, "content": "two", "turn_index": 2}]
    g = _G(lambda q, p: list(rows))
    turns = run(cp.fetch_persisted_turn_window(
        g, user_id="owner", conversation_id="conv-9",
        end_turn_index=2, window_size=2, wait_timeout=0))
    assert turns == []


@pytest.mark.parametrize("a,b", TWINS)
def test_finalize_summary_twin_sources_refused(a, b):
    sources = [a, b] + [f"src-{i}" for i in range(3, 11)]
    with pytest.raises(ValueError):
        _finalize_chat("summary-9", _summary_meta(sources))


@pytest.mark.parametrize("a,b", TWINS)
def test_finalize_summary_episode_twin_of_source_refused(a, b):
    sources = [a] + [f"src-{i}" for i in range(2, 11)]
    with pytest.raises(ValueError):
        _finalize_chat(b, _summary_meta(sources))


@pytest.mark.parametrize("a,b", TWINS)
def test_finalize_turn_twin_recall_sources_refused(a, b):
    with pytest.raises(ValueError):
        _finalize_chat("turn-9", _turn_meta([a, b]))


@pytest.mark.parametrize("a,b", TWINS)
def test_finalize_turn_episode_twin_of_recall_refused(a, b):
    with pytest.raises(ValueError):
        _finalize_chat(b, _turn_meta([a]))


@pytest.mark.parametrize("a,b", TWINS)
def test_receipt_twin_source_groups_refused(a, b):
    receipt = VerifiedReceipt(
        receipt_id="rcpt-9", revision=0,
        sources=({"type": "Episodic", "uuid": "src-a", "group_id": a, "text": "one"},
                 {"type": "Episodic", "uuid": "src-b", "group_id": b, "text": "two"}),
        source_ids=("src-a", "src-b"))
    with pytest.raises(ValueError):
        ia._receipt_params(receipt)


@pytest.mark.parametrize("a,b", TWINS)
def test_receipt_twin_source_ids_refused(a, b):
    receipt = VerifiedReceipt(
        receipt_id="rcpt-9", revision=0,
        sources=({"type": "Episodic", "uuid": a, "group_id": "personal", "text": "one"},
                 {"type": "Episodic", "uuid": b, "group_id": "personal", "text": "two"}),
        source_ids=(a, b))
    with pytest.raises(ValueError):
        ia._receipt_params(receipt)


@pytest.mark.parametrize("a,b", TWINS[:4])
def test_finalize_ingest_episode_twin_of_receipt_source_refused(a, b):
    receipt = VerifiedReceipt(
        receipt_id="rcpt-9", revision=0,
        sources=({"type": "Episodic", "uuid": a, "group_id": "personal", "text": "one"},),
        source_ids=(a,))
    g = _G(lambda q, p: [{"uuid": p["episode_uuid"]}] if "episode_uuid" in p else [])
    with pytest.raises(ValueError):
        run(ia.finalize_episode_identity(
            g, episode_uuid=b, user_id="owner", group_id="personal",
            fingerprint="fp-9", claim_token="tok-9", origin_class="owner",
            read_receipt=receipt))
    assert not g.calls


# ------------------------------------------------------------------ level 2
@pytest.mark.parametrize("a,b", TWINS)
def test_allocate_twin_user_or_conversation_same_skeleton_key(a, b):
    keys = []
    for user, conv in (("owner", a), ("owner", b), (a, "conv-9"), (b, "conv-9")):
        g = _G(lambda q, p: [{"turn_index": 1}] if "MERGE (c:ChatTurnCounter" in q else [])
        assert run(cp.allocate_turn_index(g, user, conv)) == 1
        # stored identity stays verbatim; only the skeleton key folds
        p = g.params_with("ChatTurnCounter")[-1]
        assert (p["user_id"], p["conversation_id"]) == (user, conv)
        keys.append(p["skeleton_key"])
    assert keys[0] == keys[1] and keys[2] == keys[3] and keys[0] != keys[2]


def test_counter_skeleton_unique_constraint_ensured():
    g = _G(lambda q, p: [{"turn_index": 1}] if "MERGE (c:ChatTurnCounter" in q else [])
    run(cp.allocate_turn_index(g, "owner", "conv-9"))
    queries = [q for q, _ in g.calls]
    assert any("skeleton_key IS UNIQUE" in q for q in queries)
    assert any("c.skeleton_key" in q for q in queries if "MERGE" in q)


@pytest.mark.parametrize("a,b", TWINS)
def test_claim_twin_group_or_fingerprint_same_skeleton_key(a, b):
    seen = []
    for group, fp in ((a, "fp-9"), (b, "fp-9"), ("personal", a), ("personal", b)):
        g = _G(lambda q, p: [{"token": p["token"]}]
               if "FractalIngestClaim" in q and "token" in p else [])
        assert run(ia.acquire_ingest_claim(g, group_id=group, fingerprint=fp))
        p = g.params_with("FractalIngestClaim")[-1]
        # claim_key stored format stays verbatim (no orphaned claims)
        assert p["claim_key"] == f"{group}:{fp}"
        assert p["group_id"] == group and p["fingerprint"] == fp
        seen.append(p["claim_skeleton_key"])
    assert seen[0] == seen[1] and seen[2] == seen[3] and seen[0] != seen[2]


def test_claim_skeleton_unique_constraint_ensured():
    g = _G(lambda q, p: [{"token": p["token"]}]
           if "FractalIngestClaim" in q and "token" in p else [])
    run(ia.acquire_ingest_claim(g, group_id="personal", fingerprint="fp-9"))
    queries = [q for q, _ in g.calls]
    assert any("claim_skeleton_key IS UNIQUE" in q for q in queries)


def test_claim_key_verbatim_format_unchanged():
    assert ia.claim_key("Personal", "fp") == "Personal:fp"
    assert ia.claim_key("knowledge", "abc123") == "knowledge:abc123"


# ------------------------------------------------------- honest / singleton
@pytest.mark.parametrize("a,b", HONEST)
def test_honest_pairs_stay_two(a, b):
    g = _G(lambda q, p: [{"updated": len(p.get("turn_uuids", []))}])
    run(cp.mark_turns_summarized(g, turn_uuids=[a, b], summary_uuid="summary-9"))
    assert g.params_with("turn_uuids")[-1]["turn_uuids"] == [a, b]

    rows = [{"uuid": a, "content": "one", "turn_index": 1},
            {"uuid": b, "content": "two", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(lambda q, p: list(rows)), user_id="owner", conversation_id="conv-9",
        end_turn_index=2, window_size=2, wait_timeout=0))
    assert [t["uuid"] for t in turns] == [a, b]

    _finalize_chat("summary-9", _summary_meta([a, b] + [f"src-{i}" for i in range(3, 11)]))
    _finalize_chat("turn-9", _turn_meta([a, b]))

    receipt = VerifiedReceipt(
        receipt_id="rcpt-9", revision=0,
        sources=({"type": "Episodic", "uuid": "src-a", "group_id": a, "text": "one"},
                 {"type": "Episodic", "uuid": "src-b", "group_id": b, "text": "two"}),
        source_ids=("src-a", "src-b"))
    ia._receipt_params(receipt)

    keys = []
    for group in (a, b):
        g = _G(lambda q, p: [{"token": p["token"]}]
               if "FractalIngestClaim" in q and "token" in p else [])
        run(ia.acquire_ingest_claim(g, group_id=group, fingerprint="fp-9"))
        keys.append(g.params_with("FractalIngestClaim")[-1]["claim_skeleton_key"])
    assert keys[0] != keys[1]


@pytest.mark.parametrize("a,b", TWINS)
def test_singleton_twin_shaped_id_stays_valid(a, b):
    for v in (a, b):
        assert cp._require_id(v, "id") == v
        assert ia._clean_id(v, "id") == v
        g = _G(lambda q, p: [{"updated": len(p.get("turn_uuids", []))}])
        assert run(cp.mark_turns_summarized(
            g, turn_uuids=[v], summary_uuid="summary-9")) == 1


def test_exact_duplicates_keep_honest_behaviour():
    # mark: exact dup deduped, as before
    g = _G(lambda q, p: [{"updated": len(p.get("turn_uuids", []))}])
    run(cp.mark_turns_summarized(g, turn_uuids=["l1", "l1"], summary_uuid="summary-9"))
    assert g.params_with("turn_uuids")[-1]["turn_uuids"] == ["l1"]
    # receipt: same exact group for many sources is honest
    receipt = VerifiedReceipt(
        receipt_id="rcpt-9", revision=0,
        sources=({"type": "Episodic", "uuid": "src-a", "group_id": "personal", "text": "one"},
                 {"type": "Episodic", "uuid": "src-b", "group_id": "personal", "text": "two"}),
        source_ids=("src-a", "src-b"))
    ia._receipt_params(receipt)
    # fetch: exact duplicate row is one turn, as before
    rows = [{"uuid": "l1", "content": "one", "turn_index": 1},
            {"uuid": "l1", "content": "one", "turn_index": 1},
            {"uuid": "t2", "content": "two", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(lambda q, p: list(rows)), user_id="owner", conversation_id="conv-9",
        end_turn_index=2, window_size=2, wait_timeout=0))
    assert [t["uuid"] for t in turns] == ["l1", "t2"]
