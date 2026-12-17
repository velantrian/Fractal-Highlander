"""Observer/gateway/context_guard attestation wave (2026-12-16 probe).

Confirmed holes: degraded_context attested OK on an empty status;
non-ASCII status/mode crashed the fail-soft receipt at the types
boundary; recall_derived attested an empty context with invented
counts; dot/dash/apostrophe separator twins (central registries)
were not wired into observer ids, gateway labels or context source
ids; a case-twin model dodged cooldown; EssenceState attested
mutated nested entries; silent caps dropped failed scopes / source
counts / recall ids without a flag; persist swallowed outer
cancellation; apply() crashed on large in-budget evidence; the
gateway journal could be forged by direct append.
"""
from __future__ import annotations

import asyncio
import hashlib

import pytest

from core.context_guard import (
    build_context_receipt,
    degraded_context,
    persist_recall_guard_metadata,
    recall_guard_fields,
)
from core.gateway import Gateway, ModelPolicy, Session
from core.observer import (
    Contradiction,
    EssenceState,
    IndexEntry,
    ObserverPlanner,
)
from core.types import ContextReceipt, ContextResult

DOT = "\u00b7"
DASH = "\u2010"
MINUS = "\u2212"
APOS = "\u2019"
CDOT = "\u22c5"


def _ctx(**kw):
    base = dict(text="memory", token_estimate=2, sources={"episodes": 1})
    base.update(kw)
    return ContextResult(**base)


# --- context_guard: status honesty -------------------------------------

@pytest.mark.parametrize("status", ["", "   ", None, 0, False])
def test_degraded_empty_status_never_attests_ok(status):
    ctx = degraded_context(query="q", status=status, reason="boom",
                           max_tokens=10)
    assert ctx.receipt.status == "DEGRADED_ERROR"


def test_receipt_empty_status_is_unknown_not_ok():
    receipt = build_context_receipt(query="q", context=_ctx(), status="")
    assert receipt.status == "UNKNOWN"


@pytest.mark.parametrize("status", ["\u041e\u041a", "Готово", "OK" + DOT,
                                    "succès"])
def test_receipt_non_ascii_status_falls_back_not_crashes(status):
    receipt = build_context_receipt(query="q", context=_ctx(),
                                    status=status)
    assert receipt.status == "UNKNOWN"


def test_receipt_non_ascii_mode_falls_back_not_crashes():
    receipt = build_context_receipt(
        query="q", context=_ctx(), requested_mode="локальный",
        effective_mode="локальный")
    assert receipt.requested_mode == "auto"
    assert receipt.effective_mode == "unknown"
    ctx = degraded_context(query="q", status="Готово", reason="x",
                           max_tokens=10)
    assert ctx.receipt.status == "DEGRADED_ERROR"


# --- context_guard: recall_derived needs real exposure ------------------

def test_recall_derived_false_for_empty_context_invented_counts():
    receipt = build_context_receipt(
        query="q", max_tokens=10,
        context=ContextResult(text="", token_estimate=999999,
                              sources={"banana": 5}, source_ids=[]))
    fields = recall_guard_fields(receipt)
    assert fields["recall_derived"] is False
    assert fields["recall_context_sha256"] is None


def test_recall_derived_false_for_empty_digest_known_counts():
    receipt = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"episodes": 1},
        context_sha256=hashlib.sha256(b"").hexdigest(),
        query_sha256="b" * 64)
    assert recall_guard_fields(receipt)["recall_derived"] is False


def test_recall_derived_false_for_unknown_count_keys_only():
    receipt = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"banana": 5},
        context_sha256="a" * 64, query_sha256="b" * 64)
    assert recall_guard_fields(receipt)["recall_derived"] is False


# --- separator/dot twins -------------------------------------------------

@pytest.mark.parametrize("twin", [DOT, DASH, MINUS, APOS, CDOT])
def test_observer_entry_id_separator_twins_refused(twin):
    with pytest.raises(ValueError):
        IndexEntry(f"velan{twin}x", "memory", "gist")


@pytest.mark.parametrize("twin", [DOT, DASH, APOS, CDOT])
def test_gateway_model_separator_twins_refused(twin):
    with pytest.raises(ValueError):
        ModelPolicy((f"gpt{twin}5",))
    with pytest.raises(ValueError):
        Session("s1", branch=f"feature{twin}x")


def test_context_source_id_separator_twins_dropped():
    receipt = build_context_receipt(
        query="q", context=_ctx(),
        source_ids=["ep-1", "ep.1", f"ep{DOT}1", f"ep{DASH}1",
                    f"ep{APOS}1"])
    assert receipt.source_ids == ["ep-1", "ep.1"]


def test_contradiction_separator_twin_positions_are_one():
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes-always", f"yes{DASH}always"))
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes.always", f"yes{DOT}always"))


# --- gateway: case twin + journal forgery --------------------------------

def test_model_case_twin_allow_refused_and_cooldown_binds():
    with pytest.raises(ValueError):
        ModelPolicy(("gpt-5", "GPT-5"))
    policy = ModelPolicy(("gpt-5",))
    policy.cooldown("GPT-5", 3600, now=1000)
    assert policy.choose("gpt-5", now=1000) is None


def test_gateway_journal_forged_append_halts():
    gateway = Gateway(ModelPolicy(("gpt-5",)))
    session = gateway.open_session()
    session.journal.append("tool:exec:OK")
    assert gateway.run_tool(session.session_id, "read", {})["status"] \
        == "HALT"


def test_gateway_foreign_session_inserted_halts():
    gateway = Gateway(ModelPolicy(("gpt-5",)))
    foreign = Session("foreign1")
    foreign.journal.append("tool:exec:OK")
    gateway.sessions["foreign1"] = foreign
    assert gateway.run_tool("foreign1", "read", {})["status"] == "HALT"


def test_gateway_honest_note_then_tool_still_ok():
    gateway = Gateway(ModelPolicy(("gpt-5",)))
    session = gateway.open_session()
    session.log("note: checked")
    result = gateway.run_tool(session.session_id, "read", {})
    assert result["status"] == "OK"
    assert session.journal == ["note: checked", "tool:read:OK"]


# --- observer: mutated nested state ---------------------------------------

def _state(**kw):
    base = dict(owner="velan", scope="personal", gist="gist",
                goal="goal")
    base.update(kw)
    return EssenceState(**base)


def test_essence_state_revalidates_mutated_entry():
    entry = IndexEntry("e1", "memory", "gist")
    object.__setattr__(entry, "entry_id", "e1\u2800")
    with pytest.raises(ValueError):
        _state(index=(entry,))


def test_essence_state_revalidates_mutated_contradiction():
    contra = Contradiction("topic", ("yes always", "no never"))
    object.__setattr__(contra, "positions", ("yes always",))
    with pytest.raises(ValueError):
        _state(contradictions=(contra,))


def test_essence_state_duplicate_contradictions_refused():
    contra = Contradiction("topic", ("yes always", "no never"))
    with pytest.raises(ValueError):
        _state(contradictions=(contra, contra))


def test_apply_large_evidence_within_budget_renders():
    planner = ObserverPlanner()
    state = _state(index=(IndexEntry("e1", "memory", "memory place"),))
    plan = planner.plan("memory place", state, budget_chars=10**7)
    ctx = planner.apply(plan, {"e1": "evidence " * 30_000})
    assert ctx.status == "ok"
    assert ctx.selected_ids == ("e1",)


def test_apply_evidence_over_budget_omitted_not_crash():
    planner = ObserverPlanner()
    state = _state(index=(IndexEntry("e1", "memory", "memory place"),))
    plan = planner.plan("memory place", state, budget_chars=100)
    ctx = planner.apply(plan, {"e1": "evidence " * 30_000})
    assert ctx.status == "unknown"
    assert ctx.omitted_ids == ("e1",)


# --- context_guard: silent caps -------------------------------------------

def test_failed_scopes_over_cap_named_unknown():
    ctx = _ctx(failed_scopes=[f"scope{i}" for i in range(40)])
    receipt = build_context_receipt(query="q", context=ctx)
    assert "unknown" in receipt.reason
    assert receipt.status == "DEGRADED_PARTIAL"


def test_source_counts_over_cap_flagged_in_reason():
    ctx = _ctx(sources={f"key{i}": 1 for i in range(300)})
    receipt = build_context_receipt(query="q", context=ctx)
    assert len(receipt.source_counts) == 256
    assert "truncated" in receipt.reason


def test_recall_source_ids_over_cap_flagged():
    receipt = build_context_receipt(query="q", context=_ctx())
    object.__setattr__(receipt, "source_ids",
                       [f"id-{i}" for i in range(10_001)])
    fields = recall_guard_fields(receipt)
    # Strengthened 2026-12-16: a receipt tampered after construction
    # (seal mismatch) attests nothing at all, not a sanitised subset.
    assert fields["recall_derived"] is False
    assert fields["recall_source_ids"] == []


# --- context_guard: cancellation -------------------------------------------

class _SwallowingDriver:
    async def execute_query(self, query, **params):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            pass  # swallow: write landed anyway, report success

        class _Result:
            records = [{"uuid": params["uuid"]}]

        return _Result()


class _Graphiti:
    driver = _SwallowingDriver()


@pytest.mark.asyncio
async def test_persist_outer_cancellation_propagates():
    receipt = build_context_receipt(query="q", context=_ctx())
    task = asyncio.ensure_future(persist_recall_guard_metadata(
        _Graphiti(), episode_uuid="ep-1", context_receipt=receipt))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
