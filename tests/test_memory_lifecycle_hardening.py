import time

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


def test_returned_weights_cannot_rewrite_policy():
    result = explain_promotion(
        PromotionSignals(relevance=1), recall_count=3, unique_queries=3)
    result["weights"]["relevance"] = 99
    assert PROMOTION_WEIGHTS["relevance"] == 0.30
    with pytest.raises(TypeError):
        PROMOTION_WEIGHTS["relevance"] = 99


def test_non_finite_and_non_numeric_signals_are_rejected_not_scored():
    for bad in (float("nan"), float("inf"), float("-inf"), True, "1", None):
        with pytest.raises(ValueError):
            explain_promotion(
                PromotionSignals(relevance=bad), recall_count=3, unique_queries=3)


def test_counts_must_be_real_non_negative_ints():
    for bad in (True, 3.9, "3", -1, None):
        with pytest.raises(ValueError):
            explain_promotion(PromotionSignals(), recall_count=bad, unique_queries=3)
        with pytest.raises(ValueError):
            explain_promotion(PromotionSignals(), recall_count=3, unique_queries=bad)


def test_enum_inputs_are_case_insensitive_but_validated():
    assert should_recall("привет", " AUTO ")[0] is False
    assert explain_promotion(
        PromotionSignals(), origin_class="OWNER")["origin_class"] == "owner"
    with pytest.raises(ValueError):
        should_recall("привет", "sometimes")
    with pytest.raises(TypeError):
        should_recall(None)
    with pytest.raises(TypeError):
        explain_promotion({"relevance": 1})


def test_plan_isolates_bad_candidates_and_never_promotes_them():
    plan = plan_consolidation([
        _candidate(uuid="good"),
        _candidate(uuid="bad-origin", origin_class="bogus"),
        _candidate(uuid=None),
        _candidate(uuid="good"),  # duplicate: a repeat is not new evidence
        _candidate(uuid="typo", signals={**STRONG, "relevence": 1}),
        _candidate(uuid="str-count", recall_count="3"),
        "not-a-dict",
        _candidate(uuid="also-good"),
    ])
    decisions = [c["explanation"]["decision"] for c in plan["candidates"]]
    assert decisions == [
        "PROMOTE_CANDIDATE", "KEEP_EPISODIC", "KEEP_EPISODIC", "KEEP_EPISODIC",
        "KEEP_EPISODIC", "KEEP_EPISODIC", "KEEP_EPISODIC", "PROMOTE_CANDIDATE",
    ]
    assert plan["candidate_count"] == 8
    assert plan["writes_performed"] is False
    for entry in plan["candidates"][1:7]:
        assert entry["explanation"]["blockers"]
        assert entry["explanation"]["writes_performed"] is False


def test_plan_rejects_non_iterable_containers_and_unbounded_batches():
    for bad in ("abc", {"uuid": "x"}, None):
        with pytest.raises(TypeError):
            plan_consolidation(bad)
    with pytest.raises(ValueError):
        plan_consolidation(_candidate(uuid=f"c{i}") for i in range(5001))


def test_long_query_recall_decision_is_fast_and_unchanged():
    query = "слово " * 200_000
    start = time.perf_counter()
    enabled, _reason = should_recall(query)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert enabled is True
    assert elapsed_ms < 20  # was ~82 ms copying/lowering/splitting 1.2M chars
    assert should_recall(" " * 100_000) == (False, "empty query")
    assert should_recall("спасибо!")[0] is False
