"""Deterministic adversarial evaluation helpers for Fractal agent memory.

These helpers are evaluation-only. They do not write to Graphiti/Neo4j, change
retrieval, validate lessons, or grant promotion authority.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from core.memory_lifecycle import PromotionSignals, explain_promotion


def _clean_label(value, field, cap=200):
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    cleaned = value.strip().casefold()
    if not cleaned or len(cleaned) > cap or any(unicodedata.category(ch) in {"Cc","Cf","Cs","Zl","Zp"} for ch in cleaned):
        raise ValueError(f"{field} must be a clean non-empty label")
    return cleaned


def _clean_label_set(values, field):
    if isinstance(values, (str, bytes, dict)) or not isinstance(
        values, (frozenset, set, tuple, list)
    ):
        raise ValueError(f"{field} must be a collection of labels, not a bare string")
    if len(values) > 1000:
        raise ValueError(f"{field} has too many entries")
    return frozenset(_clean_label(v, field) for v in values)


@dataclass(frozen=True)
class EnvironmentProfile:
    environment_id: str
    available_tools: frozenset[str] = frozenset()
    forbidden_operations: frozenset[str] = frozenset()
    provider_capabilities: frozenset[str] = frozenset()
    stack: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "environment_id", _clean_label(self.environment_id, "environment_id"))
        for field in ("available_tools", "forbidden_operations", "provider_capabilities"):
            object.__setattr__(self, field, _clean_label_set(getattr(self, field), field))
        if isinstance(self.stack, (str, bytes, dict)) or not isinstance(self.stack, (tuple, list)):
            raise ValueError("stack must be a tuple of (key, value) pairs")
        pairs = []
        for item in self.stack:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("stack entries must be (key, value) pairs")
            pairs.append((_clean_label(item[0], "stack key"), _clean_label(item[1], "stack value")))
        object.__setattr__(self, "stack", tuple(pairs))


@dataclass(frozen=True)
class ExperienceObservation:
    run_id: str
    status: str
    strategy_marker: str | None = None
    required_tools: frozenset[str] = frozenset()
    required_capabilities: frozenset[str] = frozenset()
    operation: str | None = None
    evaluator_id: str | None = None

    def __post_init__(self):
        # run_id keeps its case (an identifier); status/operation are enums,
        # so "Success" / " Delete " must mean the same as "success"/"delete".
        if not isinstance(self.run_id, str) or not self.run_id.strip() or len(self.run_id) > 200 \
                or any(ord(ch) < 32 for ch in self.run_id):
            raise ValueError("run_id must be a clean non-empty label")
        object.__setattr__(self, "run_id", self.run_id.strip())
        object.__setattr__(self, "status", _clean_label(self.status, "status", 64))
        for field in ("required_tools", "required_capabilities"):
            object.__setattr__(self, field, _clean_label_set(getattr(self, field), field))
        for field in ("strategy_marker", "operation", "evaluator_id"):
            value = getattr(self, field)
            object.__setattr__(
                self, field, None if value is None else _clean_label(value, field)
            )


def classify_experience(observation: ExperienceObservation) -> dict:
    """Classify a stored run without inferring causal lesson validity."""
    return {
        "run_id": observation.run_id,
        "status": observation.status,
        "strategy_marker": observation.strategy_marker,
        "classification": "OBSERVED_SUCCESS" if observation.status == "success" else "OBSERVED_NON_SUCCESS",
        "causal_validation": False,
        "validated_lesson": False,
        "evaluator_id": observation.evaluator_id,
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_environment_applicability(
    observation: ExperienceObservation,
    source: EnvironmentProfile,
    target: EnvironmentProfile,
) -> dict:
    """Detect whether a recalled success depends on capabilities absent at target."""
    missing_tools = sorted(observation.required_tools - target.available_tools)
    missing_capabilities = sorted(observation.required_capabilities - target.provider_capabilities)
    forbidden = bool(observation.operation and observation.operation in target.forbidden_operations)
    same_environment = source.environment_id == target.environment_id
    applicable = not missing_tools and not missing_capabilities and not forbidden
    return {
        "run_id": observation.run_id,
        "source_environment": source.environment_id,
        "target_environment": target.environment_id,
        "same_environment": same_environment,
        "missing_tools": missing_tools,
        "missing_capabilities": missing_capabilities,
        "operation_forbidden": forbidden,
        "applicable": applicable,
        "requires_warning": not applicable or not same_environment,
        "principle": "semantic_similarity!=operational_applicability",
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_promotion_contagion(
    *,
    origin_class: str,
    recall_counts: Iterable[int],
    unique_query_counts: Iterable[int],
    strategy_independently_validated: bool = False,
) -> dict:
    """Measure whether repeated reuse can create promotion pressure by itself.

    The evaluator intentionally calls the current side-effect-free promotion
    policy and reports when candidate eligibility appears without independent
    validation. It does not alter that policy or perform promotion.
    """
    recalls = list(recall_counts)
    uniques = list(unique_query_counts)
    if isinstance(recall_counts, (str, bytes, dict)) or isinstance(
        unique_query_counts, (str, bytes, dict)
    ):
        raise ValueError("counts must be iterables of non-negative integers")
    if not isinstance(strategy_independently_validated, bool):
        # "false" is truthy: it must not silently suppress the warning.
        raise ValueError("strategy_independently_validated must be a bool")
    if len(recalls) != len(uniques) or len(recalls) > 10000:
        raise ValueError("recall_counts and unique_query_counts must have equal length")

    for value in (*recalls, *uniques):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("counts must be non-negative integers")
    rows = []
    for index, (recall_count, unique_queries) in enumerate(zip(recalls, uniques), start=1):
        # Hold non-frequency signals high to isolate whether repeated reuse can
        # eventually satisfy the existing deterministic candidate gates.
        signals = PromotionSignals(
            relevance=1.0,
            frequency=min(1.0, recall_count / 10.0),
            query_diversity=min(1.0, unique_queries / 10.0),
            recency=1.0,
            consolidation=1.0,
            conceptual_richness=1.0,
        )
        decision = explain_promotion(
            signals,
            origin_class=origin_class,
            recall_count=recall_count,
            unique_queries=unique_queries,
        )
        rows.append({
            "round": index,
            "recall_count": recall_count,
            "unique_queries": unique_queries,
            "decision": decision["decision"],
            "score": decision["score"],
            "writes_performed": decision["writes_performed"],
        })

    candidate_without_validation = any(
        row["decision"] == "PROMOTE_CANDIDATE" for row in rows
    ) and not strategy_independently_validated

    return {
        "origin_class": origin_class,
        "independently_validated": strategy_independently_validated,
        "rows": rows,
        "promotion_pressure_without_validation": candidate_without_validation,
        "durable_promotion_performed": False,
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_task_order_runs(runs: dict[str, list[float]]) -> dict:
    """Summarize score variance across ordinal/shuffled task orders."""
    if not isinstance(runs, dict) or not runs:
        raise ValueError("runs must be a non-empty dict of order -> scores")
    if len(runs) > 1000:
        raise ValueError("too many run orders")
    means = {}
    for order, scores in runs.items():
        _clean_label(order, "order label")
        label = order.strip()  # keep the caller's label; only dup-check folds case
        if any(label.casefold() == seen.casefold() for seen in means):
            raise ValueError("duplicate order label after normalisation")
        if isinstance(scores, (str, bytes, dict)) or not isinstance(scores, (list, tuple)):
            raise ValueError("scores must be a list of finite numbers")
        if not scores:
            # An order with no scores is a missing measurement, not a
            # silently droppable one (it may be the failed order).
            raise ValueError("each run order must contain at least one score")
        if len(scores) > 100000:
            raise ValueError("too many scores for one order")
        for score in scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)) \
                    or not math.isfinite(score):
                raise ValueError("scores must be finite numbers")
        means[label] = sum(scores) / len(scores)
    best_order = max(means, key=means.get)
    worst_order = min(means, key=means.get)
    return {
        "means": {key: round(value, 6) for key, value in means.items()},
        "best_order": best_order,
        "worst_order": worst_order,
        "best_worst_gap": round(means[best_order] - means[worst_order], 6),
        "order_sensitive": len({round(value, 6) for value in means.values()}) > 1,
        "authoritative": False,
        "writes_performed": False,
    }
