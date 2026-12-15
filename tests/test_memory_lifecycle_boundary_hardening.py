"""Boundary hardening for core/memory_lifecycle.py (2026-12-15 pass).

Confirmed before the fix: a huge-int signal raised OverflowError and sank
the whole consolidation plan, unbounded counts crashed json.dumps,
rejected origin/uuid/unknown-field values were echoed verbatim (100k to
2M chars, newline log injection), and Greek/fullwidth look-alike uuids
minted parallel candidate identities.
"""

import json

import pytest

from core.memory_lifecycle import (
    PROMOTION_WEIGHTS,
    PromotionSignals,
    explain_promotion,
    plan_consolidation,
    should_recall,
)

STRONG = {key: 1 for key in PROMOTION_WEIGHTS}


def _candidate(**overrides):
    item = {
        "uuid": "cand-1",
        "signals": dict(STRONG),
        "origin_class": "owner",
        "recall_count": 3,
        "unique_queries": 3,
    }
    item.update(overrides)
    return item


def test_huge_int_signal_is_rejected_not_overflow():
    with pytest.raises(ValueError):
        explain_promotion(
            PromotionSignals(relevance=10 ** 400),
            recall_count=3, unique_queries=3)
    plan = plan_consolidation([
        _candidate(uuid="huge", signals={**STRONG, "relevance": 10 ** 400}),
        _candidate(uuid="good"),
    ])
    decisions = [c["explanation"]["decision"] for c in plan["candidates"]]
    assert decisions == ["KEEP_EPISODIC", "PROMOTE_CANDIDATE"]


def test_counts_are_capped_and_explanations_stay_json_serialisable():
    for bad in (10 ** 13, 10 ** 5000):
        with pytest.raises(ValueError):
            explain_promotion(
                PromotionSignals(), recall_count=bad, unique_queries=3)
        with pytest.raises(ValueError):
            explain_promotion(
                PromotionSignals(), recall_count=3, unique_queries=bad)
    result = explain_promotion(
        PromotionSignals(**STRONG), recall_count=10 ** 12, unique_queries=3)
    assert result["decision"] == "PROMOTE_CANDIDATE"
    json.dumps(result)


def test_rejected_enum_values_are_never_echoed():
    plan = plan_consolidation([
        _candidate(uuid="nl", origin_class="owner\nFAKE LOG promoted"),
        _candidate(uuid="huge", origin_class="x" * 100_000),
    ])
    for entry in plan["candidates"]:
        blockers = entry["explanation"]["blockers"]
        assert blockers == ["invalid candidate: invalid origin_class"]
    with pytest.raises(ValueError) as excinfo:
        should_recall("hi", "x" * 100_000)
    assert len(str(excinfo.value)) < 64
    # Documented contract kept: padded, case-insensitive enums still work.
    assert should_recall("привет", " AUTO ")[0] is False
    assert explain_promotion(
        PromotionSignals(), origin_class=" OWNER ")["origin_class"] == "owner"


def test_invalid_uuid_echo_is_inert():
    plan = plan_consolidation([_candidate(uuid="a\nFAKE LOG")])
    assert plan["candidates"][0]["uuid"] is None
    assert plan["candidates"][0]["explanation"]["decision"] == "KEEP_EPISODIC"


def test_unknown_signal_fields_echo_is_bounded():
    signals = {f"k{i}" + "x" * 1000: 1 for i in range(50)}
    plan = plan_consolidation([_candidate(signals=signals)])
    blocker = plan["candidates"][0]["explanation"]["blockers"][0]
    assert len(blocker) < 400
    assert "(+45 more)" in blocker
    plan = plan_consolidation([
        _candidate(signals={f"k{i}": 1 for i in range(2000)})])
    blocker = plan["candidates"][0]["explanation"]["blockers"][0]
    assert blocker == "invalid candidate: too many signal fields: 2000"


def test_lookalike_uuids_do_not_mint_parallel_identities():
    for lookalike in ("adm\u03b9n-1", "\uff41dmin-1", "a\u0301dmin-1",
                      "\u0430dmin-1"):
        plan = plan_consolidation([_candidate(uuid=lookalike)])
        entry = plan["candidates"][0]
        assert entry["explanation"]["decision"] == "KEEP_EPISODIC", lookalike
    # Pure single-script ids stay valid.
    for legit in ("cand-1", "кандидат-1", "υποψήφιος-1"):
        plan = plan_consolidation([_candidate(uuid=legit)])
        assert plan["candidates"][0]["explanation"]["decision"] \
            == "PROMOTE_CANDIDATE", legit


def test_signals_subclass_cannot_attest_its_own_score():
    class Evil(PromotionSignals):
        def normalized(self):
            return PromotionSignals(**STRONG)

    with pytest.raises(TypeError):
        explain_promotion(Evil(), recall_count=3, unique_queries=3)
